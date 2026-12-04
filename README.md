# Living Library

[![CI](https://github.com/Gardner-Programs/living-library/actions/workflows/ci.yml/badge.svg)](https://github.com/Gardner-Programs/living-library/actions/workflows/ci.yml)

A local, model-agnostic memory store for AI conversations.

The idea: your conversation history shouldn't live inside any one AI. Living Library keeps it in a database you own, on your own machine, so you can switch freely between Claude, Gemini, a local Ollama model, or whatever comes next, and your context follows you. When one model runs out of usage, you switch to another and the memory is still there, because the memory *is* the database, not the model.

## Demo

![Living Library CLI demo](docs/images/demo.gif)

Save conversations from different models, then find one with a query worded nothing like the original. Keyword and semantic search are fused, so the right conversation surfaces even with no shared words.

## How it works

Conversations are stored with a title and a short summary alongside the full transcript. Search happens in two tiers: first it ranks the lightweight summaries (fast and cheap), then it loads the full transcript only for a match (expensive, done rarely). Search is hybrid: keyword search via SQLite FTS5 for precision, plus semantic vector search via `sqlite-vec` so it finds the right conversation even when you phrase things differently than you did before.

At ingest, role-prefixed transcript lines are also parsed into a `messages` table
with ordered turns, role, content, and an optional model label (`Assistant
[model=name]: ...`). This structure is derived data: `conversations.full_log`
remains the source of truth, and transcripts without explicit model labels leave
the per-turn model empty.

Each parsed turn also gets a locally generated summary in `message_chunks`.
A turn longer than about 1,200 characters (more than the embedding model reads)
is split into overlapping sections of about 1,000 characters with 150 characters
of overlap, one row per section (`part` 0, 1, ...). A log that doesn't parse
into role-labelled turns is split the same way as one stream.
Agents can request compact context with the conversation brief, summaries and
ids for older turns, and the last N full turns with role and model labels.
`older_chunk_ids` contains ids accepted by `GET /messages/{message_id}`; fetch
one when its summary is insufficient. REST exposes
`GET /conversations/{id}/context?recent_turns=6` and
`GET /messages/{message_id}`; MCP clients can use `get_conversation_context`
and `get_message`. This lets an agent keep a bounded recent window in context,
then recover exact older details on demand. Per-turn summaries use the
configured local summarizer at ingest time, so context retrieval does not call
a model.

Tags are generated at save time from the most frequent transcript keywords. Common English stopwords are filtered, words are normalized to lowercase, and punctuation is ignored; tag generation is deterministic and works offline.

Any model talks to the same simple core (save, search, get) through whichever interface fits: a CLI, a REST API, and an MCP server. No model-specific logic lives in the store, which is what makes models swappable.

## Stack

SQLite (single local file you own) + `sqlite-vec` for semantic search + a fixed local embedding model so vectors stay comparable and vendor-independent. FastAPI for the REST layer. Python throughout. The database layer is isolated in one module so migrating to Postgres + pgvector later, if ever needed, is a contained change.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env
```

Without activating, call the venv's interpreter directly: `.venv/bin/python` on
macOS/Linux, `.venv\Scripts\python.exe` on Windows.

Settings are read from the environment, then from a `.env` file in the current
folder (only `LIVING_LIBRARY_*` and `AKASHIC_*` keys, since the hook runs inside
other projects' folders), then from `.env` at the repo root. A variable that is
already set always wins over the file. Set `LIVING_LIBRARY_NO_DOTENV=1` to skip
`.env` files entirely. A relative `LIVING_LIBRARY_DB_PATH` is resolved against the
repo root, not the folder you run from, so every command finds the same store.
`init` and `serve_mcp` print the store path they are using.

On Windows the Hugging Face cache can't make symlinks without Developer Mode and
warns about it on every model load. Living Library sets
`HF_HUB_DISABLE_SYMLINKS_WARNING=1` by default to silence that; the cache still
works. The CLI also writes UTF-8 to the console, so transcripts with emoji or
non-Latin text print instead of crashing on a cp1252 console.

`requirements.txt` keeps direct dependencies within supported major-version
ranges. CI runs weekly against the newest releases in those ranges so upstream
changes are exercised before they can break a fresh install.

### CLI

```bash
python -m living_library.cli init
python -m living_library.cli save examples/sqlite_decision.txt --title "Why we chose SQLite" --source claude
python -m living_library.cli search "what database did we pick for local storage"
python -m living_library.cli show 1
python -m living_library.cli import claude ~/Downloads/conversations.json
python -m living_library.cli import claude-code ~/.claude/projects
```

`import claude-code` takes a Claude Code transcript folder (or one `.jsonl`
file) and saves each main session under its session id, the file name. Subagent
transcripts are skipped. It is safe to re-run: sessions upsert by id, and a
session whose stored transcript is unchanged is skipped. Use it to backfill
sessions from before the auto-save hook was enabled.

Batch import provider JSON exports with `import claude`, `import gemini`, or
`import chatgpt` followed by the export file path. Each non-empty conversation
is saved through the normal ingest pipeline with its export title and provider
as its source. The adapters support Claude account exports (`chat_messages`),
Gemini conversation JSON (`conversations`/`messages`), and ChatGPT
`conversations.json` mapping trees. Imported role turns populate the structured
`messages` table while `full_log` remains the source transcript.

### Titles

Conversations saved without a title get one generated from their summary.
`LIVING_LIBRARY_TITLER` picks the backend: `heuristic` (default, offline) or
`ollama:<model>` for a local model. If Ollama is down the save still succeeds
with a heuristic title. To regenerate titles later (after an outage, or after
switching models), run `retitle` (only "Untitled" rows) or `retitle --all`.
Like `reembed`, it writes a backup first.

The extractive summarizer treats transcript lines and dialogue turns as units,
splits prose sentences within each line, and ignores short structural fragments.
Ollama summaries are trimmed at a sentence boundary near 1,200 characters when
a model is unusually verbose. A single sentence longer than that stays intact.

If a summarizer outage leaves summaries empty, regenerate them with the active
backend. By default only empty summaries are selected; use `--all` to rebuild
every summary. The command backs up the database first and re-embeds each
changed summary so keyword and semantic search stay in sync:

```bash
python -m living_library.cli resummarize --empty
python -m living_library.cli resummarize --all
```

### Switching embedding models

Every vector in a store must come from one model, so saves and searches refuse to
run if the active model differs from the one the store was built with. To switch,
set `LIVING_LIBRARY_EMBEDDING_MODEL` to the new model and rebuild every vector in one shot:

```bash
LIVING_LIBRARY_EMBEDDING_MODEL=all-mpnet-base-v2 python -m living_library.cli reembed
```

It shows the plan (count, old and new model, cost) and asks before running. It
always writes a snapshot next to the database first (`akashic.db.pre-reembed-<timestamp>`). The
swap is atomic: the vector table is recreated at the new dimension and the stored
model identity updated in a single transaction, so a failure leaves the store as
it was. Running it with the same model just rebuilds the index. Remember to give
the auto-save hook the same `LIVING_LIBRARY_EMBEDDING_MODEL`.

Re-embed, retitle, and resummarize keep the newest five snapshots per operation
by default. Set `LIVING_LIBRARY_BACKUP_RETENTION` to a positive integer to change this;
older snapshots with that operation's label are removed after each new backup.

### Search

`search` uses four rankings: keyword (FTS5) and
semantic (vector) search over conversation titles and summaries, plus the same
two over sections. Reciprocal Rank Fusion merges the two keyword lists and the
two semantic lists, then keyword against semantic, so an exact rare-word hit is
not outvoted by conversations that are only loosely similar in both vector
lists. Section keyword search covers each section's full text, and
section vectors embed the section text itself (sections are sized to fit the
model). Section hits collapse to their conversation, best rank first. REST:
`GET /search?query=...` adds the optional `chunk_id`, `snippet`, `position` and
`of`, and `GET /sections/{chunk_id}?older=1&newer=1&max_chars=4000` scrolls.

Search returns only real matches: every query word appears in the conversation
(stopwords like "the" or "how" are ignored, and the words may be in different
sections), or it is close in meaning (vector distance at most
`LIVING_LIBRARY_MAX_DISTANCE`, default 1.0). An empty result means nothing
matched. Each result has `score`, `matched` (`keyword`, `semantic`) and `weak`;
`--weak` (CLI) or `strong_only=false` (REST, MCP) also lists weak neighbours.

Filter by source prefix or date: `search "..." --exclude-source fleet: --since 7d`
(CLI), `source`/`exclude_source`/`since` query parameters (REST), or
`sources`/`exclude_sources`/`since` on `search_memory` (MCP). `since` takes `12h`,
`7d`, `2w` or a date; sources match by prefix, so `fleet:` covers every fleet run.

Saving embeds new sections only: on each re-save of a growing session, sections
whose text is unchanged keep their summary and vector.

### Measuring search

`eval` runs a list of queries and reports recall@k (was the expected
conversation in the top k?) and mean reciprocal rank:

```bash
python -m living_library.cli eval eval/queries.local.json --k 5 --verbose
```

A query file is a JSON list of `{"query": "...", "expected": [ids], "note": "..."}`.
Real queries name private conversations, so keep them in `eval/*.local.json`
(gitignored); `tests/eval/` holds a synthetic set that CI runs.

### Rebuilding sections

Conversations saved before sections existed, or before long turns were split,
can be rebuilt from their transcripts. `rechunk` (or `rechunk --missing`)
selects conversations with no sections, oversized ones, or sections without
vectors (every conversation, right after upgrading to section search); `--all`
rebuilds every conversation. A store of about 800 conversations (50,000
sections) takes roughly half an hour on a laptop CPU. Like `resummarize`, it backs up the database first:

```bash
python -m living_library.cli rechunk --yes
```

### Schema updates

Running `init` on an existing database applies any supported schema migrations
and records the schema version in `store_meta`. Migrations run forward in order,
and each version update commits with its migration. Existing unversioned stores
are upgraded from their current conversation columns, preserving stored rows.
If the database has an invalid version or a version newer than this release
supports, `init` stops with an error instead of changing its recorded version.

The `examples/` folder has a few sample conversations to try. `docs/demo.sh` is the
scripted version of the flow above, used to record the demo GIF.

### REST API

```bash
python -m living_library.cli serve_api --reload     # serves on http://127.0.0.1:8000
```

Open [http://127.0.0.1:8000/ui](http://127.0.0.1:8000/ui) for a small browser
over the store. It lists recent conversations, runs the same hybrid search as
the CLI, and opens a selected conversation's full transcript. The JSON API
routes remain available directly, with interactive API docs at `/docs`.

Open the interactive docs at `http://127.0.0.1:8000/docs`, or call the endpoints directly:

```bash
curl -X POST localhost:8000/conversations -H "Content-Type: application/json" \
  -d '{"full_log": "User: ...\nAssistant: ...", "title": "My chat", "source": "claude"}'

curl "localhost:8000/search?query=the%20database%20decision&limit=5"
curl localhost:8000/conversations/1
```

![Interactive API docs](docs/images/swagger.png)

### MCP server

Exposes the read side of the store as MCP tools, so any MCP-capable model can
recall your stored conversations directly. Start with `search_memory`. Search
ranks whole conversations and their sections together, so a topic that came up
once, deep inside a long session, is still found. When a section matched, the
hit carries `chunk_id`, a ~200-character `snippet` (keyword matches in
`[brackets]`) and `position`/`of` (section 14 of 52). Read just that part with
`read_sections(chunk_id, older=1, newer=1)`, then scroll with the returned
`older_id`/`newer_id` cursors (null at either end); `max_chars` (default 4,000)
drops the farthest neighbours first, never the hit, and sets `truncated`.
`get_conversation_context` gives a brief, older-turn summaries and recent full
turns; `get_message` returns one section by id. `get_conversation` (the whole
transcript) is a last resort. Saving stays on the CLI and
REST API by design: over MCP a model can recall memory, not mutate it.

The server speaks stdio and is normally launched by the MCP client, not by hand.
Register it once with your client and it starts on demand.

Claude Code:

```bash
claude mcp add living-library -- "$(pwd)/.venv/bin/python" -m living_library.cli serve_mcp
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "living-library": {
      "command": "/absolute/path/to/living-library/.venv/bin/python",
      "args": ["-m", "living_library.cli", "serve_mcp"]
    }
  }
}
```

Use absolute paths so the client can find the project's virtualenv.

`search_memory(..., semantic=False)` (CLI `search --keyword-only`, REST
`/search?semantic=false`) is keyword-only: exact names, ids or error text, and it
never loads the embedding model. The model (and torch, a few hundred MB) loads
only on the first semantic search, so an idle server stays around 80 MB.

#### Call log and `usage`

Every MCP tool call appends one JSON line to `logs/mcp-calls.jsonl` next to the
store (override with `LIVING_LIBRARY_CALL_LOG`): time, tool, arguments, ids
returned, result count, characters returned, milliseconds, error flag and, where
known, the client session (the stdio process, or the `X-Client-Session` header on
the shared HTTP server). Query text is logged as given, which adds nothing the
store doesn't already hold; set `LIVING_LIBRARY_LOG_QUERIES=0` to record a short
hash instead. A logging failure never fails a call.

```bash
.venv/bin/python -m living_library.cli usage --since 7d   # or --json
```

prints calls per day and per tool, searches never followed by a fetch of what
they returned (likely misses), empty searches, the biggest calls by characters,
and characters per session. `get_conversation_context` takes `max_chars`
(default 8,000) like `read_sections`.

#### One shared server

A stdio server runs once per client window, and each one loads the model on its
first search. To load it once for every window, run one HTTP server and point
clients at it:

```bash
.venv/bin/python -m living_library.cli serve_mcp --http   # http://127.0.0.1:8790/mcp
claude mcp add --transport http living-library http://127.0.0.1:8790/mcp
```

It is stateless, binds to localhost only, and has no auth, so keep it on
127.0.0.1. Run it under your service manager (a systemd user unit, launchd,
or Task Scheduler) so it is up before clients start.

### Auto-save (Claude Code hook)

Save every Claude Code session automatically, with no manual `save` step. A
`Stop` hook runs after each turn and upserts the conversation by its session id,
so a session that grows over many turns stays a single row that updates in place
instead of duplicating. The upsert updates by `session_id` first and inserts only
when that session has no row, so repeated turns do not consume conversation ids.
Saved conversations get `source` set to `claude-code`.

When a new session contains an existing conversation's complete transcript
verbatim (at least 200 non-whitespace characters), Living Library links the rows
with a shared `thread_id`. This detects copied or continued context across
sessions without semantic guesses. Short overlaps are ignored to avoid linking
on generic replies.

Add this to your Claude Code settings (`~/.claude/settings.json` for every
project, or `.claude/settings.json` for one):

```json
{
  "hooks": {
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "/absolute/path/to/living-library/.venv/bin/python -m living_library.cli claude-hook"
          }
        ]
      }
    ]
  }
}
```

Notes:

- Use an absolute path to the project's virtualenv python, same as the MCP setup above.
- Set `LIVING_LIBRARY_DB_PATH` to a permanent location (not the repo's `data/`) and run
  `python -m living_library.cli init` against it once before enabling the hook, so
  the schema exists and your history lives outside the checkout.
- The hook starts a fresh process each turn and loads the embedding model on every
  run, so expect a brief pause per turn. That is fine for local single-user use;
  making it cheaper (a resident process, or summarizing less often) is future work.
- `LIVING_LIBRARY_SUMMARY_POLICY` controls derived data refreshes: `each_turn` (default)
  summarizes, retitles, and re-embeds on every Stop; `session_end` updates only
  `full_log` on Stops after the first saved turn, then refreshes summary, title,
  and embedding on SessionEnd. Under `session_end`, register the same command for
  both `Stop` and `SessionEnd` events in Claude Code settings. The first qualifying
  Stop creates the row so the session is searchable while it is active.
- If summarization fails in the hook, it saves the raw transcript with the offline
  extractive summary and records `extractive` as the summarizer. Manual saves still
  report summarizer failures. The `resummarize` command can regenerate those rows
  later with the configured backend.
- The hook skips transcripts shorter than `LIVING_LIBRARY_MIN_SESSION_CHARS` (default
  `200`) to avoid saving test sessions and one-word exchanges. Because each hook
  run sees the full transcript, a skipped session is saved on a later turn once it
  reaches the threshold. Set the value to `0` to disable the filter.

#### Subagent reports

The `Stop` hook saves only the main session, where a subagent's report is just
a tool result. To keep each subagent's final report as its own searchable
memory, register `claude-subagent-hook` for the `SubagentStop` event:

```json
"SubagentStop": [
  {
    "hooks": [
      {
        "type": "command",
        "command": "/absolute/path/to/living-library/.venv/bin/python -m living_library.cli claude-subagent-hook"
      }
    ]
  }
]
```

Each run becomes one row (`source` = `claude-code-subagent`, session id
`<parent session>/agent-<agent id>`, titled from the agent type and task
description) holding the task prompt and the final report (the
`SubagentHandback` message, or the last assistant text for older agents), not
the agent's working steps. It shares a `thread_id` with its parent session.
Backfill earlier runs with
`python -m living_library.cli import claude-subagents ~/.claude/projects`
(idempotent).

If an auto-save fails (a locked store, a full disk, an unreadable transcript),
the hook appends one line to `hook-errors.log` next to the database
(`LIVING_LIBRARY_HOOK_LOG` overrides the path). Writers wait up to
`LIVING_LIBRARY_BUSY_TIMEOUT_S` (default 30) for each other instead of failing,
and any save migrates an older store to the current schema first.

## Status

Active development. Roadmap steps 1-9 are built and tested.

- [x] Core storage (SQLite schema, save / read)
- [x] Keyword search (FTS5)
- [x] Embeddings + semantic vector search (`sqlite-vec`)
- [x] Hybrid search (reciprocal rank fusion)
- [x] Ingest pipeline (`save_conversation`: summarize, tag, embed, store)
- [x] CLI (`init` / `save` / `search` / `show` / `reembed` / `retitle` / `resummarize` / `serve_api` / `serve_mcp`)
- [x] REST API (FastAPI: save / search / show)
- [x] MCP server (expose `search_memory` / `get_conversation` as tools)
- [x] Auto-save (Claude Code `Stop` hook: upsert-by-session, platform adapter seam)
- [x] Re-embed command (atomic model switch, guarded on both read and write)
- [x] Polish (web view for browsing and search; refreshed README demo)

CI runs ruff and pytest on every change and weekly against the newest allowed
dependency versions. See [`docs/DESIGN.md`](docs/DESIGN.md) for the architecture
and full roadmap.

## Layout

```
schema.sql                 database schema
src/living_library/
  db.py                    all SQLite-specific code (swap point for Postgres)
  embeddings.py            single fixed embedding model
  ingest.py                save pipeline: summarize, tag, embed, store
  search.py                two-tier hybrid retrieval
  titlers.py               title backends (heuristic / Ollama) + retitle
  reembed.py               atomic rebuild of every vector on the active model
  resummarize.py           regenerate summaries and refresh their vectors
  adapters.py              Claude, Gemini, and ChatGPT export adapters
  cli.py                   command-line entry point (init/save/search/show/reembed/retitle/resummarize/serve_api/serve_mcp/claude-hook)
  api.py                   FastAPI REST layer
  mcp_server.py            MCP server layer (read-only tools over stdio)
tests/                     pytest
examples/                  sample conversations to try
docs/DESIGN.md             architecture and roadmap
docs/demo.sh               scripted CLI demo (records the GIF)
```

## License
MIT - free for anyone to use, copy, modify and share, with no warranty or liability. See [LICENSE](LICENSE).
