# living-library
Local, model-agnostic memory store for AI conversations (SQLite + FTS5 + sqlite-vec hybrid search); CLI, REST API and MCP server. Status: active. Python package is still `living_library` (GitHub repo renamed Gardner-Programs/living-library).
Use when: saving, searching or retrieving past conversations across models; working on the memory store, its MCP server, or embeddings.

## Run
- MCP server `living-library` (local scope, this folder only; other windows use tools/command-tower): HTTP to the shared server below. Stdio fallback: `LIVING_LIBRARY_DB_PATH=~/.akashic/akashic.db .venv/bin/python -m living_library.cli serve_mcp`
- Shared MCP server: user unit `living-library-mcp` (deploy/living-library-mcp.service), `serve_mcp --http` on 127.0.0.1:8790/mcp; command-tower uses it when up, else spawns stdio.
- CLI: `.venv/bin/python -m living_library.cli init|save|search|show|import|rechunk|resummarize|reembed|retitle|eval|serve_api|serve_mcp`
- Usage: `cli usage --since 7d` reads the MCP call log (~/.akashic/logs/mcp-calls.jsonl).
- Search eval: `cli eval ~/.akashic/eval-queries.local.json` (private queries; never commit them)
- REST: `... cli serve_api --reload` (127.0.0.1:8000)
- Tests: `.venv/bin/python -m pytest -q`; lint: `ruff check`

## Layout
- src/living_library/ - package (db.py is the only SQLite-specific code; cli.py entry point; core service, API, MCP)
- tests/ - pytest; schema.sql - DB schema; examples/ - sample transcripts
- docs/DESIGN.md - architecture and roadmap; HANDOFF.md - decisions already made (do not relitigate)
- data/ - repo-local DB (dev only); .env.example - config template (copy to .env)
- .venv/ - Python venv

## Gotchas
- Torch loads lazily (first semantic search); `search --keyword-only` / `semantic=False` never loads it. Keep heavy imports out of module level on the server path (tests/test_lazy_torch.py).
- One fixed embedding model per store (default all-MiniLM-L6-v2, 384 dims); changing `LIVING_LIBRARY_EMBEDDING_MODEL` requires `reembed`.
- Real DB is ~/.akashic/akashic.db (private; not the repo's data/). The venv path is hardcoded in the `living-library-mcp` unit and command-tower; recreate the venv and update them if the folder moves.
- `LIVING_LIBRARY_TITLER`: heuristic (default) or ollama:<model>.
- If the living-library MCP fails to connect, check the venv path and DB path first.
- Subagent final reports are saved by a `SubagentStop` hook (`cli claude-subagent-hook`) as
  their own rows (source `claude-code-subagent`, threaded to the parent). Backfill: `cli import claude-subagents ~/.claude/projects`.
- Failed auto-saves are logged to `~/.akashic/hook-errors.log` (the hook's own output goes to /dev/null).
- After a schema change, run `rechunk --yes` if sections are missing; it backs up first. A long-running reader blocks its final write.
- Renamed from akashic-codex (#49). The `akashic_codex` package is a shim (same modules) and
  `AKASHIC_*` env vars still work, so old hooks/configs don't break; use the new names in new code.
  DB files keep the `akashic.db` name on purpose.

## See also
- README.md - long human/GitHub page (setup, hook, API)
- docs/DESIGN.md, HANDOFF.md
