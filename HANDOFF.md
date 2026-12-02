# Living Library: Handoff

Paste this to a fresh Claude instance to continue the project.

## What this is

Living Library is a local, model-agnostic memory store for AI conversations. The point: conversation history lives in a database the user owns, not inside any one model, so the user can switch between Claude, Gemini, a local Ollama model, etc., and keep their context. The memory IS the database.

## Decisions already made (don't relitigate)

- **Name:** Living Library (repo folder `living-library`, package `living_library`).
- **Database:** SQLite, single local file. Chosen for local-first ownership, privacy, zero server, single-user. All SQLite code is isolated in `db.py` so a future Postgres + pgvector move is contained.
- **Semantic search:** via the `sqlite-vec` extension.
- **Embeddings:** ONE fixed local model (`all-MiniLM-L6-v2`, 384 dims, sentence-transformers). Vectors from different models are not comparable, so this never changes mid-store. The user is free to choose a different model, but it is fixed for a store's lifetime (changing it means re-embedding everything). This is the project's core rule.
- **Language:** Python throughout.
- **This is a portfolio piece** meant to prove SQL + Python skill, and a tool the user actually uses daily. Pinned on the user's GitHub profile.

## Architecture

Layers: model (client, generation only) -> interface (CLI, REST, and MCP done) -> core service (ingest/embed/search) -> `db.py` (only SQLite-specific code) -> SQLite + sqlite-vec.

Retrieval is two-tier and hybrid: search ranks lightweight summaries first (keyword via FTS5 + semantic via vectors), then loads the full transcript only on a confirmed match. Summaries, tags, and embeddings are generated ONCE at ingest, never at query time.

## Current state

Roadmap steps 1-9 done and tested, plus two quality-of-life features shipped since. Core: storage, FTS5 keyword search, embeddings + semantic vector search, hybrid search (reciprocal rank fusion), the ingest pipeline (`save_conversation`), the CLI (`init` / `save` / `search` / `show` / `serve_api` / `serve_mcp` / `claude-hook`), the REST API (FastAPI: `POST /conversations`, `GET /search`, `GET /conversations/{id}`, interactive `/docs`), and the MCP server (FastMCP over stdio, read-only tools for search and conversation retrieval).

Shipped since the numbered roadmap:
- **Embedder identity + search guard (PR #16):** a generic `store_meta(key, value)` table with `db.get_meta`/`set_meta` (upsert via `ON CONFLICT`). `ingest.ensure_embedder_identity` stamps `embedding_model` + `embedding_dim` once at first ingest (dimension taken from the real vector; `db.py` never imports `embeddings`, staying decoupled). `search.assert_active_embedder` raises `RuntimeError` if the active model differs from the stored one, lenient (no-op) when unstamped.
- **Real pluggable summarizer (PR #22):** replaced the `full_log[:200]` placeholder. `src/living_library/summarizers.py` exposes an `LIVING_LIBRARY_SUMMARIZER` seam. Default `extractive`: sentence-split, embed each, rank by cosine similarity to the centroid of all sentence vectors, select within a ~300-char budget in document order (offline, no new deps). Optional `ollama:<model>`: abstractive via a local Ollama server over stdlib `urllib`, fail-loud (`RuntimeError`) on error, `LIVING_LIBRARY_OLLAMA_HOST` overrides the endpoint. Each conversation records its `summarizer` backend in a new column (the summarizer may vary between saves, unlike the fixed embedder). `suggest_tags` is still a placeholder seam.
- **Auto-save via a Claude Code hook (#19):** live sessions are captured automatically instead of via manual `cli save`. Schema gained nullable `session_id` (UNIQUE) + `thread_id` on `conversations`, plus AFTER UPDATE/DELETE FTS triggers so the keyword index tracks in-place edits. `db.upsert_conversation` upserts by `session_id` (`ON CONFLICT ... DO UPDATE ... RETURNING id`); `db.delete_vector` lets a fresh embedding replace the old one on update; `ingest.save_session` is the session-keyed sibling of `save_conversation` (upsert + replace-vector). Capture is quarantined in `adapters.py`: `claude_transcript_to_log` flattens Claude Code's JSONL transcript into a `full_log` (keeps `user`/`assistant` text, drops thinking/tool/noise). The `claude-hook` CLI command reads the hook's stdin JSON (`session_id` + `transcript_path`), calls the adapter, and upserts with `source="claude-code"`. Platform-specific parsing lives ONLY in adapters (Gemini/ChatGPT are #21); the store and `save_session` stay format-agnostic. `thread_id` rides on the row but nothing sets it yet (see linking follow-up). README documents enabling the hook.

**Re-embed command (#18):** `reembed.py` + `cli reembed [--yes]`. Embeds every summary with the active model outside any transaction (so the live hook is not blocked), then under `BEGIN IMMEDIATE` embeds anything that changed mid-run and calls `db.replace_all_vectors`, which drops and recreates `summary_vectors` at the new dimension and upserts the identity in `store_meta`, all in one transaction. `ensure_embedder_identity` now also refuses a model mismatch on write, and runs before the row is inserted so a refused save writes nothing.

**Titles + retitle:** `titlers.py` (`LIVING_LIBRARY_TITLER`: `heuristic` default, `ollama:<model>` with heuristic fallback on failure). `save_conversation`/`save_session` title from the summary when none is given; `cli retitle [--all] [--yes]` backs up then regenerates. The live hook runs with `LIVING_LIBRARY_TITLER=ollama:gemma4:12b`.

**Resummarize + hook fallback (#33):** `cli resummarize [--empty|--all] [--yes]` backs up the database, regenerates empty summaries by default or every summary with `--all`, and replaces matching vectors. Claude hook summarization errors fall back to the offline extractive backend so the raw transcript is still saved; manual saves remain fail-loud.

**Auto-save summary policy (#34):** `LIVING_LIBRARY_SUMMARY_POLICY` defaults to `each_turn`. `session_end` updates only the raw transcript on later Stop events, preserving its summary, title, and vector; SessionEnd refreshes derived data. The first qualifying Stop creates the searchable row.

The REST app includes a small `/ui` browser for recent memories, hybrid search, and opening full transcripts. The README terminal demo GIF has been refreshed to show titles. Public repo (`Gardner-Programs/living-library`) with CI (ruff check + ruff format --check + pytest), an issue/PR workflow, and a polished README. `data/*.db` is gitignored.

## Files

`schema.sql`, `src/living_library/{db,embeddings,ingest,search,reembed,resummarize,summarizers,adapters,cli,api,mcp_server}.py`, `src/living_library/store.html` (REST-backed browser UI), `tests/{test_smoke,test_cli,test_api,test_mcp,test_reembed,test_resummarize,conftest}.py`, `docs/DESIGN.md` (full 9-step roadmap + deferred-decision notes), `.github/workflows/ci.yml`.

## Commands

- Setup: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`, then `cp .env.example .env`.
- Tests: `pytest -q`. Lint: `ruff check src tests` and `ruff format --check src tests`.
- CLI: `python -m living_library.cli {init | save <file> --title "..." | search <query> | show <id> | reembed [--yes] | retitle [--all] [--yes] | resummarize [--empty|--all] [--yes] | serve_api | serve_mcp | claude-hook}`. (`claude-hook` reads a Claude Code Stop-hook payload on stdin; not run by hand.)
- Config (env vars, see `.env.example`): `LIVING_LIBRARY_DB_PATH`, `LIVING_LIBRARY_EMBEDDING_MODEL` (fixed per store), `LIVING_LIBRARY_SUMMARIZER` (`extractive` | `ollama:<model>`), `LIVING_LIBRARY_OLLAMA_HOST`.

## Testing approach

A `mock_embed` fixture in `conftest.py` patches `embed` at its usage sites (`ingest.embed`, `search.embed`, not `embeddings.embed`) with a deterministic 384-dim vector, wired into the `cli_db` (test_cli) and `client` (test_api) isolation fixtures. `test_smoke.py` uses the REAL model as integration coverage (including the extractive summarizer). The Ollama backend is tested offline by monkeypatching `urllib.request.urlopen` (a `BytesIO` holding fake JSON for the success case, a function raising `URLError` for fail-loud), so CI never needs a server. Dispatch tests monkeypatch the module-level `summarizers.SUMMARIZER`. CLI tests drive `main()` via patched `sys.argv`; API tests use FastAPI `TestClient` + `dependency_overrides` on `get_conn`.

## Deferred decisions (logged in DESIGN.md)

- **Embedder identity / `store_meta`: DONE (PR #16).** Re-embed (#18) built on it.
- **Structured messages:** conversations are an opaque `full_log` blob; a `messages` table (role + per-turn `model`) would support swapping models mid-conversation and precise context re-injection once a chat exceeds a model's window. Keep `full_log` as the source of truth. Trigger: import adapters or a render/chat UI. Backlog #20.
- **Schema versioning and migrations (#25): DONE.** `init_db()` tracks `schema_version` in `store_meta` and applies ordered forward-only migrations from `src/living_library/migrations.py`. Unversioned stores are classified by their existing conversation columns, and invalid/newer versions fail clearly.

## Next step

**#19 auto-save is DONE** (built this session; see the auto-save bullet under Current state). The store now captures live Claude Code sessions automatically. Follow-ups that fell out of the work:

- **Thread linking (verbatim first):** `thread_id` exists on the row but nothing sets it. This is the cross-model continuity goal (run out of usage on Claude, continue on Gemini, come back to Claude with no gap). Agreed design: when a new session's transcript *contains* an existing conversation's text, auto-link them under one `thread_id`. Do **verbatim** overlap detection first (strong textual proof, safe to auto-link silently); leave semantic/suggested linking as a later, lower-confidence tier. Its own issue; do not fold into the core.
- **#25 schema versioning + migrations** (filed this session): `init` cannot alter an existing table; needed before real data accumulates.

**Existing backlog:** #20 structured messages (per-turn role + model), #21 import adapters (Gemini/ChatGPT, siblings to the new Claude adapter in `adapters.py`), #23 summarizer follow-ups (extractive fragments on structured/dialogue text; Ollama needs a soft length cap).

**As of 2026-11-21 Claude drives this repo.** The user handed implementation over; Claude writes the code, tests, and docs and ships via PR. The earlier guide-and-review mode no longer applies unless the user reframes a specific piece as learning.

**Chunk summaries and compact agent context (#46):** every parsed turn is stored
with a local ingest-time summary in `message_chunks`. REST context and message
endpoints plus MCP `get_conversation_context` / `get_message` expose the brief,
recent full turns, older summary pointers, and on-demand exact chunk retrieval.
See README and `docs/DESIGN.md` for the behavior.

**Deep search and setup (Dec 2026, branches ll/setup-fixes -> ll/chunk-windowing -> ll/chunk-search -> ll/search-eval):**
`.env` is loaded at import (never overriding set variables) and a relative DB path resolves
against the repo root. `import claude-code <folder>` backfills sessions. Turns over 1,200 chars
are windowed into ~1,000-char sections with 150 overlap (`message_chunks.part`); `init_db` now
applies migrations (4: part/role/model, 5: `chunks_fts` + `chunk_vectors`). Search fuses
conversation FTS/vectors with section FTS/vectors; hits carry `chunk_id`/`snippet`/`position`/`of`,
and `read_sections` scrolls with cursors. `rechunk` backfills sections and their vectors. `eval`
reports recall@k; private queries live outside the repo (`~/.akashic/eval-queries.local.json`).

## Conventions

- **Attribution:** commits through PR #26 carry none. From 2026-11-21 commits end with `Co-Authored-By: Claude` and PR bodies with the Claude Code footer (the user's call). Ship via feature branch (in a worktree) -> PR -> CI green -> squash merge.
- Ruff: `select = E,W,F,I,UP,B,SIM`, line length 100. Bugbear `extend-immutable-calls` allows FastAPI `Depends`/`Query` in argument defaults. CI runs both `ruff check` and `ruff format --check`. A narrow `filterwarnings` silences Starlette's third-party httpx2 deprecation.
- Tests: descriptive names that read as the spec, no per-test docstrings (module + fixture docstrings only).
- Source docstrings: numpy-style on the core (`db`/`ingest`/`search`/`embeddings`); light one-line docstrings on thin interface handlers (`cli` commands, `api` endpoints).

## User preferences

Concise and direct. No em dashes or obvious AI formatting.
