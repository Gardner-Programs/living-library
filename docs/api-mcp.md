# Living Library: REST API and MCP server

## REST API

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

![Interactive API docs](images/swagger.png)

## MCP server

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

## Call log and `usage`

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

## One shared server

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
