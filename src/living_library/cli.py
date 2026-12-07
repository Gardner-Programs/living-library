"""Command-line entry point. The fastest way to test the store as you build.

Usage:
    python -m living_library.cli init
    python -m living_library.cli save <file.txt> --title "..." --source claude
    python -m living_library.cli search "what did I decide about the database?"
    python -m living_library.cli show <id>
    python -m living_library.cli serve_api [--host ... --port ... --reload]
    python -m living_library.cli serve_mcp
    python -m living_library.cli claude-hook   (Claude Code Stop hook; reads stdin JSON)
    python -m living_library.cli reembed [--yes]
    python -m living_library.cli retitle [--all] [--yes]
    python -m living_library.cli resummarize [--empty|--all] [--yes]
    python -m living_library.cli import claude-code <folder|session.jsonl>
    python -m living_library.cli rechunk [--missing|--all] [--yes]
    python -m living_library.cli eval [queries.json] [--k 5] [--verbose]
    python -m living_library.cli usage [--since 7d] [--top 5] [--json]
"""

import argparse
import json
import sys
from pathlib import Path

from living_library import db
from living_library.adapters import (
    chatgpt_export,
    claude_export,
    claude_subagent_report,
    claude_transcript_to_log,
    gemini_export,
)
from living_library.ingest import save_conversation, save_session
from living_library.search import search
from living_library.settings import REPO_ROOT, env


def cmd_init(args):
    """Create the database."""
    db.init_db()
    print(f"Database Initialized: {db.DB_PATH}")


def cmd_serve_api(args):
    """Start the HTTP API server."""
    import uvicorn

    uvicorn.run("living_library.api:app", host=args.host, port=args.port, reload=args.reload)


def cmd_serve_mcp(args):
    """Start the MCP server: stdio (launched by an MCP client) or one shared HTTP server."""
    from living_library.mcp_server import run_mcp

    # stdout carries the MCP protocol, so the path goes to stderr.
    print(f"Living Library store: {db.DB_PATH}", file=sys.stderr)
    if args.http:
        print(f"Serving MCP on http://{args.host}:{args.port}/mcp", file=sys.stderr)
    run_mcp(http=args.http, host=args.host, port=args.port)


def cmd_save(args):
    """Store a conversation read from a file; print its new id."""
    conn = db.connect()
    full_log = Path(args.file).read_text(encoding="utf-8")
    title = args.title
    source = args.source
    conv_id = save_conversation(conn, full_log, title, source)
    print(f"Conversation saved ID: {conv_id}")


def claude_code_transcripts(path: str) -> list[Path]:
    """List main-session Claude Code transcripts under a folder (or one .jsonl file).

    Subagent transcripts (``subagents/agent-*.jsonl``) are skipped: the auto-save
    hook only records main sessions, and an import should match it.
    """
    root = Path(path).expanduser()
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"No such file or folder: {root}")
    return sorted(
        file
        for file in root.rglob("*.jsonl")
        if "subagents" not in file.parts and not file.name.startswith("agent-")
    )


def import_claude_code(conn, path: str) -> dict[str, int]:
    """Save Claude Code session transcripts, keyed by session id (the file name).

    Idempotent: sessions upsert by session_id, and a session whose stored
    transcript already matches is skipped without re-summarizing.
    """
    min_chars = int(env("MIN_SESSION_CHARS", "200"))
    counts = {"saved": 0, "unchanged": 0, "skipped": 0, "failed": 0}
    for file in claude_code_transcripts(path):
        session_id = file.stem
        try:
            full_log = claude_transcript_to_log(str(file))
            if len(full_log.strip()) < min_chars:
                counts["skipped"] += 1
                continue
            existing = conn.execute(
                "SELECT full_log FROM conversations WHERE session_id = ?", (session_id,)
            ).fetchone()
            if existing is not None and existing["full_log"] == full_log:
                counts["unchanged"] += 1
                continue
            save_session(conn, session_id, full_log, source="claude-code")
            counts["saved"] += 1
        except Exception as error:  # noqa: BLE001 - one bad file is reported and counted; the import continues
            print(f"Failed {file}: {error}", file=sys.stderr)
            counts["failed"] += 1
    return counts


SUBAGENT_SOURCE = "claude-code-subagent"


def subagent_session_id(parent_session_id: str, agent_id: str) -> str:
    """Stable row key for one subagent run: the parent session plus the agent id."""
    return f"{parent_session_id}/agent-{agent_id}"


def subagent_thread(conn, parent_session_id: str) -> str:
    """Thread a subagent report should join so it stays linked to its parent session.

    Uses the parent's thread if it has one. Otherwise the parent's session id is
    the thread key, and an already-saved parent row is moved onto it (the parent's
    own Stop hook keeps it there; see cmd_claude_hook).
    """
    row = conn.execute(
        "SELECT id, thread_id FROM conversations WHERE session_id = ?", (parent_session_id,)
    ).fetchone()
    if row is not None and row["thread_id"]:
        return row["thread_id"]
    if row is not None:
        db.assign_thread(conn, [row["id"]], parent_session_id)
    return parent_session_id


def save_subagent_report(conn, parent_session_id: str, agent_id: str, transcript: str) -> bool:
    """Save a subagent's task + final report as its own row; False if it had no report."""
    report = claude_subagent_report(transcript)
    if not report["full_log"]:
        return False
    title = None
    if report["description"]:
        kind = report["agent_type"] or "subagent"
        title = f"Subagent ({kind}): {report['description']}"[:200]
    from living_library.summarizers import SUMMARIZER, _extractive, summarize

    try:
        summary = summarize(report["full_log"])
        if not summary or not summary.strip():
            raise RuntimeError("summarizer returned an empty summary")
        summarizer = SUMMARIZER
    except Exception as error:  # noqa: BLE001 - any summarizer failure falls back to extractive and is printed
        print(f"Summarizer failed; saved with extractive fallback: {error}", file=sys.stderr)
        summary, summarizer = _extractive(report["full_log"]), "extractive"
    save_session(
        conn,
        subagent_session_id(parent_session_id, agent_id),
        report["full_log"],
        title=title,
        source=SUBAGENT_SOURCE,
        thread_id=subagent_thread(conn, parent_session_id),
        summary_override=summary,
        summarizer_override=summarizer,
    )
    return True


def cmd_claude_subagent_hook(args):
    """Auto-save entry point for a Claude Code SubagentStop hook (JSON on stdin).

    Stores the subagent's task and final report (not its working steps), linked
    to the parent session's thread.
    """
    data = json.loads(sys.stdin.read())
    session_id = data["session_id"]
    agent_id = data.get("agent_id")
    transcript = data.get("agent_transcript_path")
    if not transcript and agent_id and data.get("transcript_path"):
        parent = Path(data["transcript_path"])
        transcript = str(parent.with_suffix("") / "subagents" / f"agent-{agent_id}.jsonl")
    if not transcript or not Path(transcript).exists():
        print("No subagent transcript; skipped")
        return
    agent_id = agent_id or Path(transcript).stem.removeprefix("agent-")
    db.init_db()
    if not save_subagent_report(db.connect(), session_id, agent_id, transcript):
        print("Subagent produced no report; skipped")


def import_claude_subagents(conn, path: str) -> dict[str, int]:
    """Backfill subagent reports from ``<session>/subagents/agent-*.jsonl`` files.

    Idempotent: a run whose stored log already matches is left alone.
    """
    root = Path(path).expanduser()
    files = [root] if root.is_file() else sorted(root.rglob("subagents/agent-*.jsonl"))
    counts = {"saved": 0, "unchanged": 0, "skipped": 0, "failed": 0}
    for file in files:
        parent_session_id = file.parent.parent.name
        agent_id = file.stem.removeprefix("agent-")
        try:
            report = claude_subagent_report(str(file))
            if not report["full_log"]:
                counts["skipped"] += 1
                continue
            existing = conn.execute(
                "SELECT full_log FROM conversations WHERE session_id = ?",
                (subagent_session_id(parent_session_id, agent_id),),
            ).fetchone()
            if existing is not None and existing["full_log"] == report["full_log"]:
                counts["unchanged"] += 1
                continue
            save_subagent_report(conn, parent_session_id, agent_id, str(file))
            counts["saved"] += 1
        except Exception as error:  # noqa: BLE001 - one bad report is reported and counted; the import continues
            print(f"Failed {file}: {error}", file=sys.stderr)
            counts["failed"] += 1
    return counts


def cmd_import(args):
    """Import every conversation in a provider export file."""
    if args.format == "claude-subagents":
        db.init_db()
        counts = import_claude_subagents(db.connect(), args.file)
        print(
            f"Imported {counts['saved']} subagent reports ({counts['unchanged']} unchanged, "
            f"{counts['skipped']} without a report, {counts['failed']} failed)"
        )
        return
    if args.format == "claude-code":
        db.init_db()
        counts = import_claude_code(db.connect(), args.file)
        print(
            f"Imported {counts['saved']} sessions ({counts['unchanged']} unchanged, "
            f"{counts['skipped']} too short, {counts['failed']} failed)"
        )
        return
    parsers = {"claude": claude_export, "gemini": gemini_export, "chatgpt": chatgpt_export}
    conversations = parsers[args.format](args.file)
    conn = db.connect()
    imported = 0
    for conversation in conversations:
        full_log = conversation["full_log"]
        if not full_log or not full_log.strip():
            continue
        save_conversation(
            conn,
            full_log,
            title=conversation.get("title"),
            source=args.format,
        )
        imported += 1
    print(f"Imported {imported} conversations")


def cmd_claude_hook(args):
    """Auto-save entry point, invoked by a Claude Code Stop hook.

    Claude Code hands us its payload as JSON on stdin. We pull out the session
    id and the path to the session transcript, flatten that transcript (via the
    Claude adapter) into a single log, and upsert it via save_session, so a
    session that grows over many turns updates one row instead of duplicating.
    """
    raw = sys.stdin.read()
    data = json.loads(raw)
    session_id = data["session_id"]
    transcript_path = data["transcript_path"]
    event = data.get("hook_event_name", "Stop")
    full_log = claude_transcript_to_log(transcript_path)
    min_chars = int(env("MIN_SESSION_CHARS", "200"))
    if len(full_log.strip()) < min_chars:
        print("Session below minimum length; skipped")
        return
    # Bring an older store up to this release's schema before writing to it.
    db.init_db()
    conn = db.connect()
    policy = env("SUMMARY_POLICY", "each_turn").strip().lower()
    if policy not in {"each_turn", "session_end"}:
        raise ValueError("LIVING_LIBRARY_SUMMARY_POLICY must be 'each_turn' or 'session_end'")
    # Keep the transcript current without spending time on generation or embeddings.
    # A new session still needs its initial summary so it is searchable.
    if (
        policy == "session_end"
        and event != "SessionEnd"
        and (conversation_id := db.update_session_log(conn, session_id, full_log)) is not None
    ):
        from living_library.ingest import store_sections
        from living_library.summarizers import _extractive

        store_sections(conn, conversation_id, full_log, _extractive)
        return
    from living_library.summarizers import SUMMARIZER, _extractive, summarize

    try:
        summary = summarize(full_log)
        if not summary or not summary.strip():
            raise RuntimeError("summarizer returned an empty summary")
        summarizer = SUMMARIZER
    except Exception as error:  # noqa: BLE001 - any summarizer failure falls back to extractive and is printed
        # A local generation outage must not discard the raw transcript from a
        # Stop hook. Preserve it with the offline extractive summary instead.
        print(f"Summarizer failed; saved with extractive fallback: {error}", file=sys.stderr)
        summary, summarizer = _extractive(full_log), "extractive"
    # Subagent reports saved before this session's first row wait on its session
    # id as their thread; join that thread so the two stay linked.
    waiting = conn.execute(
        "SELECT 1 FROM conversations WHERE thread_id = ? LIMIT 1", (session_id,)
    ).fetchone()
    save_session(
        conn,
        session_id,
        full_log,
        source="claude-code",
        thread_id=session_id if waiting else None,
        summary_override=summary,
        summarizer_override=summarizer,
    )


def cmd_reembed(args):
    """Rebuild every vector with the active embedding model, after confirming."""
    from living_library.reembed import plan_reembed, reembed_store

    conn = db.connect()
    plan = plan_reembed(conn)
    old = plan["old_model"] or "unstamped"
    if plan["old_dim"]:
        old += f" ({plan['old_dim']} dims)"
    print(f"Re-embed {plan['count']} conversations: {old} -> {plan['new_model']}")
    print(f"Estimated cost: ${plan['cost']:.2f} (local model)")
    print("A backup of the database is written first.")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        print("Aborted")
        return
    result = reembed_store(conn)
    print(f"Re-embedded {result['count']} conversations with {result['model']} ({result['dim']} dims)")


def cmd_retitle(args):
    """Regenerate titles with the active titler, after confirming."""
    from living_library.titlers import TITLER, retitle_store

    conn = db.connect()
    scope = "every conversation" if args.all else "untitled conversations"
    print(f"Retitle {scope} with {TITLER}. A backup of the database is written first.")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        print("Aborted")
        return
    result = retitle_store(conn, all_rows=args.all)
    print(f"Backup written to {result['backup']}")
    print(f"Retitled {result['count']} of {result['scanned']} conversations")


def cmd_resummarize(args):
    """Regenerate selected summaries and their vectors, after confirming."""
    from living_library.resummarize import plan_resummarize, resummarize_store

    conn = db.connect()
    plan = plan_resummarize(conn, empty_only=not args.all)
    scope = "empty summaries" if not args.all else "every conversation"
    print(f"Resummarize {scope} ({plan['count']} rows) with {plan['summarizer']}.")
    print("A backup of the database is written first; changed summaries are re-embedded.")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        print("Aborted")
        return
    result = resummarize_store(conn, empty_only=not args.all)
    print(f"Backup written to {result['backup']}")
    print(f"Resummarized {result['count']} conversations")
    if result.get("skipped"):
        print(f"Kept the old summary for {result['skipped']} with nothing to summarize")


def cmd_rechunk(args):
    """Rebuild per-section rows from each transcript, after confirming."""
    from living_library.rechunk import plan_rechunk, rechunk_store

    db.init_db()
    conn = db.connect()
    plan = plan_rechunk(conn, missing_only=not args.all)
    scope = "every conversation" if args.all else "conversations missing sections"
    print(f"Rechunk {scope} ({plan['count']} rows). A backup of the database is written first.")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        print("Aborted")
        return

    def progress(done, total):
        if done % 25 == 0 or done == total:
            print(f"  {done}/{total}", file=sys.stderr)

    result = rechunk_store(conn, missing_only=not args.all, progress=progress)
    print(f"Backup written to {result['backup']}")
    print(f"Rechunked {result['count']} conversations into {result['sections']} sections")


def cmd_eval(args):
    """Report search recall@k over a query file (default eval/queries.local.json)."""
    from living_library.evaluate import evaluate, load_queries

    report = evaluate(db.connect(), load_queries(args.file), k=args.k)
    for result in report["results"]:
        if args.verbose or result["rank"] is None:
            mark = f"rank {result['rank']}" if result["rank"] else "MISS"
            print(f"{mark:>8}  {result['query']}  (want {result['expected']}, got {result['top']})")
    print(
        f"recall@{report['k']}: {report['recall']:.2f} "
        f"({round(report['recall'] * report['total'])}/{report['total']}), "
        f"MRR: {report['mrr']:.2f}"
    )


def cmd_show(args):
    """Print a full conversation by id, or exit nonzero if it does not exist."""
    conn = db.connect()
    row = db.get_conversation(conn, args.id)
    if row is None:
        print(f"No conversation with id {args.id}", file=sys.stderr)
        sys.exit(1)
    print(f"{row['title']}  (id {row['id']}, source: {row['source']}, {row['created_at']})")
    print(row["full_log"])


def cmd_usage(args):
    """Summarise the MCP call log: calls per day and tool, likely misses, biggest calls."""
    from living_library import usage
    from living_library.search import parse_since

    lines = usage.read_log()
    if args.since:
        bound = parse_since(args.since).replace(" ", "T")
        lines = [ln for ln in lines if ln["ts"][:19] >= bound]
    if not lines:
        print(f"No MCP calls logged yet ({usage.log_path()})")
        return
    summary = usage.summarize(lines, top=args.top)
    print(json.dumps(summary, indent=2) if args.json else usage.format_summary(summary))


def cmd_search(args):
    """Search stored conversations and print the ranked matches."""
    conn = db.connect()
    results = search(
        conn,
        args.query,
        args.limit,
        args.source,
        args.exclude_source,
        args.since,
        strong_only=not args.weak,
        semantic=not args.keyword_only,
    )
    if not results:
        print("No matches found")
        return
    for result in results:
        flag = " (weak)" if result.get("weak") else ""
        print(f"[{result['id']}] {result['title']}{flag}")
        print(f"{result['summary']}")
        if result.get("chunk_id") is not None:
            where = f"section {result['position']} of {result['of']}, id {result['chunk_id']}"
            print(f"  > {result['snippet']}  ({where})")


def _utf8_console() -> None:
    """Never crash printing a transcript on a console with a narrow encoding (Windows cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    _utf8_console()
    parser = argparse.ArgumentParser(prog="living_library", description="Local AI memory store")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create the database").set_defaults(func=cmd_init)

    p_save = sub.add_parser("save", help="store a conversation from a text file")
    p_save.add_argument("file")
    p_save.add_argument("--title")
    p_save.add_argument("--source")
    p_save.set_defaults(func=cmd_save)

    p_import = sub.add_parser(
        "import", help="batch import a provider export or Claude Code session transcripts"
    )
    p_import.add_argument(
        "format", choices=("claude", "gemini", "chatgpt", "claude-code", "claude-subagents")
    )
    p_import.add_argument(
        "file",
        help="provider export JSON file, or for claude-code/claude-subagents a folder or .jsonl",
    )
    p_import.set_defaults(func=cmd_import)

    p_hook = sub.add_parser(
        "claude-hook", help="auto-save from a Claude Code Stop hook (reads JSON on stdin)"
    )
    p_hook.set_defaults(func=cmd_claude_hook)

    p_subhook = sub.add_parser(
        "claude-subagent-hook",
        help="save a subagent's final report from a SubagentStop hook (reads JSON on stdin)",
    )
    p_subhook.set_defaults(func=cmd_claude_subagent_hook)

    p_reembed = sub.add_parser("reembed", help="rebuild all vectors with the active embedding model")
    p_reembed.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p_reembed.set_defaults(func=cmd_reembed)

    p_retitle = sub.add_parser("retitle", help="regenerate titles with the active titler")
    p_retitle.add_argument("--all", action="store_true", help="retitle every conversation")
    p_retitle.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p_retitle.set_defaults(func=cmd_retitle)

    p_resummarize = sub.add_parser("resummarize", help="regenerate summaries")
    scope = p_resummarize.add_mutually_exclusive_group()
    scope.add_argument("--empty", action="store_true", help="regenerate empty summaries (default)")
    scope.add_argument("--all", action="store_true", help="regenerate every summary")
    p_resummarize.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p_resummarize.set_defaults(func=cmd_resummarize)

    p_rechunk = sub.add_parser("rechunk", help="rebuild per-section rows from transcripts")
    rescope = p_rechunk.add_mutually_exclusive_group()
    rescope.add_argument(
        "--missing", action="store_true", help="only rows missing or with oversized sections"
    )
    rescope.add_argument("--all", action="store_true", help="rebuild every conversation")
    p_rechunk.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p_rechunk.set_defaults(func=cmd_rechunk)

    p_eval = sub.add_parser("eval", help="measure search recall@k over a query file")
    p_eval.add_argument("file", nargs="?", default=str(REPO_ROOT / "eval" / "queries.local.json"))
    p_eval.add_argument("--k", type=int, default=5)
    p_eval.add_argument("--verbose", action="store_true", help="show every query, not only misses")
    p_eval.set_defaults(func=cmd_eval)

    p_usage = sub.add_parser("usage", help="summarise how the MCP server is used")
    p_usage.add_argument("--since", help="only calls since: 7d, 2w, 12h, a date")
    p_usage.add_argument("--top", type=int, default=5, help="how many biggest calls to list")
    p_usage.add_argument("--json", action="store_true", help="print the summary as JSON")
    p_usage.set_defaults(func=cmd_usage)

    p_search = sub.add_parser("search", help="search stored conversations")
    p_search.add_argument("query")
    p_search.add_argument("--limit", type=int, default=5)
    p_search.add_argument("--source", action="append", help="only sources starting with this (repeatable)")
    p_search.add_argument(
        "--exclude-source", action="append", help="drop sources starting with this, e.g. fleet:"
    )
    p_search.add_argument("--since", help="only conversations saved since: 7d, 2w, 12h, a date")
    p_search.add_argument("--weak", action="store_true", help="also show weak results with no real match")
    p_search.add_argument(
        "--keyword-only",
        action="store_true",
        help="exact-term search only; skips the embedding model (fast, no torch)",
    )
    p_search.set_defaults(func=cmd_search)

    p_show = sub.add_parser("show", help="print a full conversation by id")
    p_show.add_argument("id", type=int)
    p_show.set_defaults(func=cmd_show)

    p_serve = sub.add_parser("serve_api", help="start the HTTP API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true", help="auto-restart on code change (dev)")
    p_serve.set_defaults(func=cmd_serve_api)

    p_serve_mcp = sub.add_parser("serve_mcp", help="start the MCP server")
    p_serve_mcp.add_argument("--http", action="store_true", help="one shared HTTP server for every window")
    p_serve_mcp.add_argument("--host", default="127.0.0.1")
    p_serve_mcp.add_argument("--port", type=int, default=8790)
    p_serve_mcp.set_defaults(func=cmd_serve_mcp)

    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as e:  # noqa: BLE001 - top-level CLI handler: print, log hook errors, exit 1
        print(f"Error: {e}", file=sys.stderr)
        if args.func in (cmd_claude_hook, cmd_claude_subagent_hook):
            log_hook_error(e)
        sys.exit(1)


HOOK_LOG_MAX_BYTES = 1_000_000


def hook_log_path() -> Path:
    """Where auto-save failures are recorded: hook-errors.log next to the store."""
    return Path(env("HOOK_LOG", str(Path(db.DB_PATH).parent / "hook-errors.log")))


def log_hook_error(error: BaseException) -> None:
    """Append one line per failed auto-save.

    The Claude Code hook discards its own output, so without this a failed save
    (a locked store, a full disk, a bad transcript) leaves no trace. The file
    rotates to ``.1`` past about 1 MB. Logging problems are ignored: the hook
    must never fail louder than the save it reports.
    """
    import traceback
    from datetime import datetime

    try:
        path = hook_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > HOOK_LOG_MAX_BYTES:
            path.replace(path.with_name(path.name + ".1"))
        where = traceback.extract_tb(error.__traceback__)[-1] if error.__traceback__ else None
        origin = f" ({Path(where.filename).name}:{where.lineno})" if where else ""
        stamp = datetime.now().isoformat(timespec="seconds")
        with path.open("a", encoding="utf-8") as log:
            log.write(f"{stamp} {type(error).__name__}: {error}{origin}\n")
    except OSError:
        pass


if __name__ == "__main__":
    main()
