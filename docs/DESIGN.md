# Living Library Design

## Goal

A local memory store for AI conversations that is owned by the user and independent of any model. Switch models freely; the history persists because it lives in the database, not the model.

Three design priorities, in order:

1. **Model-agnostic.** No model-specific logic in the store. Any model is a client.
2. **Local and private.** One file on the user's machine. Shared only when the user chooses.
3. **Useful daily.** Saving is one easy step; search actually finds the right thing.

## Layers

```
   AI model (Claude / Gemini / Ollama / ...)   <- generation only; just a client
                  |
        interface (CLI + web view + REST + MCP)  <- stable contract: save, search, get
                  |
          core service (Python)                 <- ingest, embed, search
                  |
        database layer (db.py)                  <- the ONLY SQLite-specific code
                  |
          SQLite + sqlite-vec  (data/akashic.db)
```

The model does generation only. The service owns storage, summarization-at-ingest, the single fixed embedding model, and search. The model asks "what do I know about X", gets summaries back, and requests the full log only when it wants it. Nothing in the database knows which model asked.

## Data model

`conversations` (id, title, summary, source, created_at, full_log)
`messages` (conversation_id, turn_index, role, content, model), derived at ingest
`message_chunks` (id, conversation_id, turn_index, summary, content), also derived at ingest
`tags` (id, name) and `conversation_tags` (many-to-many)
`conversations_fts` (FTS5 over title + summary) for keyword search
`summary_vectors` (vec0, embedding of the summary) for semantic search

See `schema.sql`.

## Dependency compatibility

Direct dependencies are listed in `pyproject.toml` with supported major
version ranges. CI runs weekly as well as on changes, installing the newest
releases within those ranges before linting and running the test suite. This
surfaces upstream compatibility breaks while keeping fresh installs away from
unreviewed major releases.

## Retrieval: two tiers + hybrid

Tier 1, cheap: rank over summaries. Tier 2, expensive: load full_log only on a match.

Hybrid ranking combines keyword search (FTS5, high precision, exact terms) with semantic search (vectors, high recall, catches rephrasings). Merge and de-duplicate into one ranked list. Return lightweight rows from search; never return full_log from the search call.

Tags are suggested once during ingest from frequent transcript keywords. The
offline extractor lowercases words, ignores punctuation and common English
stopwords, then returns up to five keywords with deterministic alphabetical
tie-breaking. Tags complement search metadata and require no model service.

## The embedding rule

Pick ONE embedding model and use it for everything written to and queried against the store. Vectors from different models are not comparable. Use a local model (`all-MiniLM-L6-v2`, 384 dims, via sentence-transformers) to stay vendor-independent. Store the model name so future-you can re-embed if you ever switch. The schema vector dimension must match the model.

Summaries can be regenerated with `cli resummarize [--empty|--all] [--yes]`.
The default scope repairs missing or whitespace-only summaries; `--all` rebuilds
the entire summary corpus. The command writes a database backup first and updates
each corresponding vector with the active embedder. The Claude Code hook uses the
offline extractive summarizer if its configured backend fails, preserving the raw
transcript and recording the fallback provenance. Manual saves remain fail-loud.

The Claude Code auto-save hook also skips transcripts shorter than
`LIVING_LIBRARY_MIN_SESSION_CHARS` (default `200`). The check runs against the flattened
transcript before summarization or database access; skipped sessions can be saved
on a later turn once the cumulative transcript reaches the threshold. Set the
value to `0` to save every session.

`LIVING_LIBRARY_SUMMARY_POLICY` defaults to `each_turn`, preserving the original Stop
hook behavior. Set it to `session_end` and register the hook for both `Stop` and
`SessionEnd`: Stop upserts the raw `full_log` while preserving the current title,
summary, and vector, and SessionEnd runs the full derived-data pipeline. The first
qualifying Stop still creates a searchable row. This reduces repeated generation
and embedding work while keeping the transcript current throughout the session.
Session-keyed writes update the existing conversation row first and insert only
for a new session. This avoids consuming an AUTOINCREMENT id on each subsequent
turn without changing the schema or requiring a migration.

The extractive summarizer splits sentences within transcript lines so speaker
turns and list items remain useful units. It removes common heading/list
markers and skips fragments shorter than 20 characters when substantive units
exist. Ollama output has a generous 1,200-character soft cap: verbose output is
trimmed at the last sentence boundary within the cap, while a lone overlong
sentence is preserved whole.

Session ingest links threads when the new full transcript contains an existing
conversation's complete transcript verbatim. The match must be at least 200
non-whitespace characters; short common exchanges are not reliable evidence.
The database layer performs the SQLite substring lookup, while ingest assigns
one thread ID to all matched rows and their existing thread members. Semantic
similarity is not used to auto-link conversations.

Database snapshots written by `reembed`, `retitle`, and `resummarize` are
retained per operation label. `LIVING_LIBRARY_BACKUP_RETENTION` sets the positive number
to keep, defaulting to 5; each new snapshot prunes older snapshots only for its
own label.

## Two AI backends, two different rules

The system uses AI in two places, and they have opposite swap rules. Do not conflate them.

- **Summarizer (pluggable, optional, local-capable).** Generates a conversation's summary. Summaries are plain text, so any backend is interchangeable: default to a local model (e.g. Ollama) to avoid paid tokens, allow switching via config, and keep generation optional (save raw now, summarize on demand later, e.g. a `/summarize` command). Never hardcode one provider, never make it mandatory. Use the env-var-plus-default config pattern (see `embeddings.py`).
- **Embedder (fixed, swappable only via full re-embed).** Turns a summary into a vector for semantic search. Vectors only have meaning relative to the model that made them, so the whole store must use one model. The config mechanism looks identical to the summarizer (env var + default), but the rule is set-once-before-first-ingest, not change-freely. Switching is allowed only by re-embedding the entire corpus at once (see stretch ideas), which may also require recreating the vector table at the new dimension.

## Why SQLite

Local-first, single file the user owns, zero server to run or secure, single-user so the one-writer limit never bites. The only tradeoff is that vector search comes from the `sqlite-vec` add-on rather than being built in. All SQLite code is isolated in `db.py`, so a future move to Postgres + pgvector is a contained change, not a rewrite.

## Schema Versioning & Migrations

To safely evolve the database schema over time without data loss or breaking existing stores, Living Library records a `schema_version` in `store_meta`. `init_db()` runs forward-only migration steps defined in `src/living_library/migrations.py` that are newer than the store's recorded version, bumping the version in the same transaction as each step. A fresh database gets the current schema directly; an unversioned older store is identified from its existing columns and upgraded from that version. Invalid or newer-than-supported versions fail clearly rather than being overwritten. Migration 1 adds summarizer provenance and migration 2 adds session and thread identifiers.

## Build roadmap

1. **Core storage.** Implement `db.connect` / `db.init_db`. Save and read a conversation. Prove the round trip with a test.
2. **Keyword search.** Wire up FTS5; `search()` returns summary rows for a query.
3. **Embeddings.** Implement `embeddings.embed`; add `sqlite-vec`; store and query summary vectors.
4. **Hybrid search.** Merge keyword + semantic results into one ranked list.
5. **Ingest pipeline.** `summarize` + `suggest_tags`, wired into `save_conversation`.
6. **CLI.** Make init / save / search / show all work end to end.
7. **REST API.** Wrap the core in FastAPI so any client can call it.
8. **MCP server.** Expose `search_memory` and `get_conversation` as MCP tools so any MCP-capable model can use the store directly.
9. **Polish.** Small web view or TUI for demos; README screenshots.

The polish step includes a lightweight browser at `/ui`, served by the REST
application. It browses recent conversation summaries, submits hybrid searches,
and opens the full transcript only after a user selects a result. The page uses
the existing JSON API, ships as package data, and adds no frontend dependencies.

## Stretch ideas

Moved to [DESIGN-STRETCH.md](DESIGN-STRETCH.md) (structured messages, context builder, importers, re-embedding).
