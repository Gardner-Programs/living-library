# Plan: deep search + setup fixes (drafted 2026-12-01, start 2026-12-02)
Covers the two incoming issues ("search can't find a topic inside a long conversation" and
"setup and Windows rough edges"), plus related work found while checking the live store.

## What the live store shows (~/.akashic/akashic.db, 2026-12-01)
- 678 conversations, but only 2,027 rows in `message_chunks`. **589 conversations have no chunks**
  (all fleet:* runs and 89 of 194 claude-code sessions were saved before #46, or their logs
  don't parse into turns). Chunk search over today's data would miss most of the store.
- Chunk sizes: average 712 chars, 398 over 1,000, largest 142,823 (a whole unparsed log as one "turn").
  all-MiniLM-L6-v2 reads only ~256 tokens (~1,000 chars), so embedding a raw turn embeds only its start.
- 27 summaries are shared by more than one conversation (the duplicate-summary symptom in the issue).
- command-tower's `memory_search`/`memory_read` wrap this MCP server, so result-shape changes reach it.

## Order of work
PR A first: small and safe, and it fixes the "wrong store" trap before anything rebuilds data.

### PR A - setup and Windows fixes (issue 2), ~1 session
1. README: add `pip install -e .` to install. Give Windows commands next to POSIX ones
   (`.venv\Scripts\python.exe`, `.venv\Scripts\activate`).
2. Load `.env`: a ~15-line stdlib parser in `settings.py`, called once at import (doesn't override
   variables already set). No new dependency. Find the file at the repo root or in the current folder.
3. `DB_PATH`: resolve a relative path against the repo root instead of the current folder, and
   print the resolved path in `init` and at `serve_mcp` startup (stderr). Keep the `akashic.db`
   name: AGENTS.md says DB files keep it on purpose, so we decline the issue's rename suggestion.
4. `.gitignore`: add `data/*.db*` and `*.bak-*` so backups never get committed.
5. `cli import claude-code <folder|file.jsonl>`: session id comes from the filename, then
   `claude_transcript_to_log` and `save_session`. Idempotent, because it upserts by session_id.
   Also backfills the 89 old claude-code sessions.
6. CLI start: `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` (and the same for stderr).
7. Set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` by default in `embeddings.py`, and document it.
8. LICENSE: already done (16dd962). Close that item.
Tests: .env loading, relative DB_PATH from another folder, import claude-code on a fixture
folder, and test_rename passing from outside the repo root.

### PR B - chunk backfill + windowing (prerequisite for search), ~1 session
1. Chunking: split any turn over ~1,200 chars into overlapping windows (~1,000 chars, 150 overlap).
   Give each window its own chunk row. Needs a `part` column, or turn_index + offset; decide in PR.
   Logs that don't parse into turns get windowed as one stream. This fixes the 142k-char "turn".
2. `cli rechunk [--missing|--all] [--yes]`: back up, then rebuild chunks for the conversations
   that need them. Same pattern as `resummarize` (back up first, compute outside the transaction,
   write under BEGIN IMMEDIATE).
3. Summary cleanup in `summarizers.py` (from the "Related" note): strip markdown (`**`, `#`, code
   fences, list bullets) before splitting sentences, drop fragments that start mid-sentence or are
   shorter than N words, and skip boilerplate turns (system prompts, tool-only, "Caveat:" lines).
   Then `resummarize --all` and `retitle --all` fix the 27 duplicates.

### PR C - chunk-level search (issue 1), ~1-2 sessions
1. Migration 4: `chunks_fts` (fts5, external content on `message_chunks`, indexing `summary` AND
   `content`; content is what catches the exact rare keyword from the trial). Add ai/ad/au triggers
   like `conversations_fts`, and rebuild once.
2. `chunk_vectors` vec0 table (chunk_id PK, conversation_id column, same dimension). Embed the
   window text, not the summary (windows fit the model now). Store it at ingest.
3. `search()`: four lists (conv FTS, conv vec, chunk FTS, chunk vec). Collapse chunk hits to their
   conversation (best rank wins), fuse with RRF, and return the optional `chunk_id` and a ~200-char
   `snippet` (FTS5 `snippet()` for keyword hits). Return shape stays the same and adds fields only,
   so command-tower keeps working.
4. MCP/REST: pass `chunk_id` through. Each search hit also says where the section sits
   (`position: 14`, `of: 52`), so the caller can tell how deep into the session it is.
5. Scroll by section (owner's request, 2026-12-01), so only the relevant parts enter context:
   new MCP tool `read_sections(chunk_id, older=0, newer=0, max_chars=4000)`, plus a REST twin.
   - Returns the hit section plus up to N neighbours on each side, oldest to newest. Each one has
     its id, position, role, model and full text.
   - Also returns cursors: `older_id` and `newer_id` (null at either end). The caller keeps
     scrolling with `read_sections(older_id, older=2)` and never loads the whole log.
   - `max_chars` caps the reply: it trims the far neighbours first and never the hit, and says
     `truncated: true` so the caller knows to page.
   - Neighbours are found by (turn_index, part) order in `message_chunks`, so this depends on
     PR B's windowing. Windows of one long turn scroll like any other sections.
   - command-tower: add a thin `memory_sections` wrapper (or a `chunk_id` mode on `memory_read`)
     so other windows can scroll too.
   - The search_memory docstring describes the flow: search, then read_sections on the hit,
     then scroll; get_conversation only as a last resort. `get_message` stays as an alias.
   - Tests: reading the first or last section (null cursor), the char cap trims neighbours
     but not the hit, and paging from a cursor yields the next sections with no gaps or repeats.
6. `reembed` and `resummarize` cover `chunk_vectors`. `replace_all_vectors` rebuilds both tables
   at the new dimension in one transaction. The embedder guard applies to both.
7. Cost check: about 678 conversations × (turns/windows) embeddings at ingest. Time a full backfill;
   if hook latency hurts, embed chunks on SessionEnd only (the summary policy already splits Stop
   and SessionEnd).

### PR D - search eval (do alongside C, so "done means verified" has a number)
- `tests/eval/` or `cli eval`: ~20 queries, each with its expected conversation id, taken from the real store
  (keywords seen only mid-session, the trial keyword, rephrasings). Report recall@5 before and
  after PR C. Keep private queries out of the repo: read them from a gitignored file, and commit a
  synthetic fixture version for CI.

## Verify (each PR)
`ruff check`, `ruff format --check`, `pytest -q`, then on a COPY of ~/.akashic/akashic.db:
run the migration, backfill and search for the trial keyword through `cli search` and command-tower
`memory_search`. Swap in the real store only after the copy checks out (backup first, restore = mv).

## Open questions for the owner
- Where should the issues live? File both as GitHub issues on Gardner-Programs/living-library
  (gh isn't installed here; use the web or install gh).
- Should fleet:* runs be chunk-searchable too? (Default: yes, they're most of the store.)
