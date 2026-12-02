"""Record each MCP tool call, and summarise the record.

One JSON line per call goes to ``<store folder>/logs/mcp-calls.jsonl`` (override
with LIVING_LIBRARY_CALL_LOG): when, which tool, its arguments, the ids it
returned, how many results, how many characters, how long it took, and whether
it failed. That answers what ``eval`` can't: in real use, how often is memory
searched, what does it cost in context, and does a search lead anywhere.

Query text is logged as given (the store already holds the full transcripts);
LIVING_LIBRARY_LOG_QUERIES=0 records a short hash instead. Logging never fails a
tool call: any error while writing is swallowed.
"""

import contextvars
import functools
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from living_library import db
from living_library.settings import env

LOG_MAX_BYTES = 20_000_000
# Set per request by the HTTP server from the X-Client-Session header, so calls
# from different windows sharing one server can be told apart.
client_session: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "client_session", default=None
)
_TRANSPORT_SESSION = {"value": None}


def set_process_session(value: str | None) -> None:
    """For stdio (one server process per client window), the session is the process."""
    _TRANSPORT_SESSION["value"] = value


def log_path() -> Path:
    return Path(env("CALL_LOG", str(Path(db.DB_PATH).parent / "logs" / "mcp-calls.jsonl")))


def _hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _ids(result) -> dict[str, list[int]]:
    """Pull conversation, chunk and message ids out of a tool result."""
    found: dict[str, list[int]] = defaultdict(list)

    def add(kind, value):
        if isinstance(value, int) and value not in found[kind]:
            found[kind].append(value)

    rows = result if isinstance(result, list) else [result]
    for row in rows:
        if not isinstance(row, dict):
            continue
        if "full_log" in row or "title" in row:
            add("conversation", row.get("id"))
        add("conversation", row.get("conversation_id"))
        add("chunk", row.get("chunk_id"))
        for section in row.get("sections") or []:
            add("chunk", section.get("id"))
        for turn in row.get("recent_turns") or []:
            add("chunk", turn.get("chunk_id"))
    return dict(found)


def record(tool: str, args: dict, result, elapsed_ms: float, error: BaseException | None):
    """Append one line for a tool call. Never raises."""
    try:
        args = dict(args)
        if "query" in args and env("LOG_QUERIES", "1") == "0":
            args["query"] = _hash(str(args["query"]))
        if error is None:
            text = json.dumps(result, default=str)
            count = len(result) if isinstance(result, list) else 1
        else:
            text, count = "", 0
        line = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "tool": tool,
            "args": args,
            "ids": _ids(result) if error is None else {},
            "results": count,
            "chars": len(text),
            "ms": round(elapsed_ms, 1),
            "error": error is not None,
            "session": client_session.get() or _TRANSPORT_SESSION["value"],
        }
        if error is not None:
            line["error_type"] = type(error).__name__
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > LOG_MAX_BYTES:
            path.replace(path.with_name(path.name + ".1"))
        with path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(line, default=str) + "\n")
    except Exception:  # noqa: BLE001 - logging must never break a tool call
        pass


def logged(fn):
    """Wrap a tool function so every call is recorded. Keeps the signature for MCP."""

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        import inspect

        try:
            bound = inspect.signature(fn).bind(*a, **kw)
            bound.apply_defaults()
            args = dict(bound.arguments)
        except TypeError:
            args = {"args": a, **kw}
        start = time.perf_counter()
        try:
            result = fn(*a, **kw)
        except BaseException as error:
            record(fn.__name__, args, None, (time.perf_counter() - start) * 1000, error)
            raise
        record(fn.__name__, args, result, (time.perf_counter() - start) * 1000, None)
        return result

    return wrapper


# ---- reading the log ----

FETCH_TOOLS = {"get_conversation", "read_sections", "get_message", "get_conversation_context"}


def read_log(path: Path | None = None) -> list[dict]:
    path = path or log_path()
    lines = []
    for p in (path.with_name(path.name + ".1"), path):
        if not p.exists():
            continue
        for raw in p.read_text(encoding="utf-8").splitlines():
            try:
                lines.append(json.loads(raw))
            except ValueError:
                continue
    return lines


def summarize(lines: list[dict], top: int = 5, followup_window_s: int = 900) -> dict:
    """Calls per day and per tool, likely misses, the biggest calls, characters per session.

    A search counts as followed up when the same session (or, with no session,
    any caller) fetches one of the conversations or sections it returned within
    ``followup_window_s`` seconds. Searches that returned nothing count as misses.
    """
    per_day: dict[str, Counter] = defaultdict(Counter)
    per_tool: Counter = Counter()
    chars_per_tool: Counter = Counter()
    sessions: dict[str, dict] = {}
    for line in lines:
        day = line["ts"][:10]
        per_day[day][line["tool"]] += 1
        per_tool[line["tool"]] += 1
        chars_per_tool[line["tool"]] += line.get("chars", 0)
        if line.get("session"):
            s = sessions.setdefault(line["session"], {"calls": 0, "chars": 0})
            s["calls"] += 1
            s["chars"] += line.get("chars", 0)

    def when(line):
        return datetime.fromisoformat(line["ts"]).timestamp()

    searches = [ln for ln in lines if ln["tool"] == "search_memory" and not ln.get("error")]
    fetches = [ln for ln in lines if ln["tool"] in FETCH_TOOLS and not ln.get("error")]
    empty, unfollowed, followed = [], [], 0
    for search in searches:
        if not search.get("results"):
            empty.append(search)
            continue
        convs = set(search["ids"].get("conversation", []))
        chunks = set(search["ids"].get("chunk", []))
        t0 = when(search)
        hit = False
        for fetch in fetches:
            if not 0 <= when(fetch) - t0 <= followup_window_s:
                continue
            if search.get("session") and fetch.get("session") != search.get("session"):
                continue
            args = fetch.get("args", {})
            if (
                args.get("conv_id") in convs
                or args.get("chunk_id") in chunks
                or (args.get("message_id") in chunks)
            ):
                hit = True
                break
        if hit:
            followed += 1
        else:
            unfollowed.append(search)

    def brief(line):
        args = line.get("args", {})
        what = args.get("query") or args.get("conv_id") or args.get("chunk_id")
        return {
            "ts": line["ts"],
            "tool": line["tool"],
            "what": what,
            "chars": line.get("chars", 0),
            "session": line.get("session"),
        }

    biggest = sorted(lines, key=lambda ln: ln.get("chars", 0), reverse=True)[:top]
    return {
        "calls": len(lines),
        "errors": sum(1 for ln in lines if ln.get("error")),
        "per_day": {day: dict(c) for day, c in sorted(per_day.items())},
        "per_tool": {
            tool: {"calls": n, "chars": chars_per_tool[tool]} for tool, n in per_tool.most_common()
        },
        "searches": len(searches),
        "searches_followed_up": followed,
        "searches_empty": [brief(s) for s in empty],
        "searches_not_followed_up": [brief(s) for s in unfollowed],
        "biggest_calls": [brief(ln) for ln in biggest],
        "sessions": dict(sorted(sessions.items(), key=lambda kv: -kv[1]["chars"])),
    }


def format_summary(s: dict) -> str:
    out = [f"{s['calls']} calls, {s['errors']} errors"]
    out.append("\nPer tool (calls, chars returned):")
    for tool, v in s["per_tool"].items():
        out.append(f"  {tool:26} {v['calls']:5}  {v['chars']:>10,}")
    out.append("\nPer day:")
    for day, tools in s["per_day"].items():
        detail = ", ".join(f"{t} {n}" for t, n in sorted(tools.items()))
        out.append(f"  {day}  {sum(tools.values()):4}  ({detail})")
    out.append(
        f"\nSearches: {s['searches']}, followed by a fetch: {s['searches_followed_up']}, "
        f"empty: {len(s['searches_empty'])}, "
        f"results never fetched: {len(s['searches_not_followed_up'])}"
    )
    for label, rows in (
        ("Empty searches", s["searches_empty"]),
        ("Searches with no follow-up (likely misses)", s["searches_not_followed_up"]),
    ):
        if rows:
            out.append(f"\n{label}:")
            out += [f"  {r['ts'][:16]}  {r['what']}" for r in rows[-10:]]
    out.append("\nBiggest calls:")
    out += [
        f"  {r['chars']:>9,}  {r['tool']}({r['what']})  {r['ts'][:16]}" for r in s["biggest_calls"]
    ]
    if s["sessions"]:
        out.append("\nPer session (calls, chars):")
        out += [f"  {k:30} {v['calls']:5}  {v['chars']:>10,}" for k, v in s["sessions"].items()]
    return "\n".join(out)


def process_session_id() -> str:
    return f"pid-{os.getpid()}"
