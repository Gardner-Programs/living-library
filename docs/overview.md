# Living Library: how it works, stack, status, layout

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

CI runs ruff and pytest on every change and weekly, from the locked versions. See [`DESIGN.md`](DESIGN.md) for the architecture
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
