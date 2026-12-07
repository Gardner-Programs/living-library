# Living Library
[![CI](https://github.com/Gardner-Programs/living-library/actions/workflows/ci.yml/badge.svg)](https://github.com/Gardner-Programs/living-library/actions/workflows/ci.yml)

A local, model-agnostic memory store for AI conversations: SQLite + FTS5 + sqlite-vec hybrid search, with a CLI, REST API and MCP server. Status: active. Your history lives in a database you own, so you can switch between Claude, Gemini or a local model and the memory follows.
Use when: saving, searching or retrieving past conversations across models; working on the store, its MCP server or embeddings.

![Living Library CLI demo](docs/images/demo.gif)

## Run
- Setup: `uv sync --locked && cp .env.example .env` (details: docs/setup.md).
- CLI: `.venv/bin/python -m living_library.cli init|save|search|show|import|rechunk|resummarize|reembed|retitle|usage|eval|serve_api|serve_mcp`
- Shared MCP server (127.0.0.1:8790/mcp): `systemctl --user status living-library-mcp`
- Units: living-library-mcp.service
- REST: `cli serve_api` (127.0.0.1:8000). Scripts: `scripts/health`, `scripts/stats` (`ws scripts living-library`).

## Verify
`./check` - ruff, lock check, pytest (204 tests), gitleaks, import and `--help` smoke. CI does the same with uv.

## Decisions
- `db.py` is the only SQLite-specific module, so a later Postgres + pgvector move stays contained.
- `akashic_codex` is a deliberate alias shim for the old name; `AKASHIC_*` env vars still work. Keep both.
- Real store is outside the repo (default `~/.akashic/akashic.db`); the DB keeps the `akashic.db` name on purpose.

## Layout
- src/living_library/ - package (db, ingest, search, cli, api, mcp_server); src/akashic_codex/ - shim
- tests/ - pytest; schema.sql - DB schema; examples/ - sample transcripts
- scripts/ - health, stats; deploy/ - systemd unit; .env.example - config template
- HANDOFF.md - decisions already made (do not relitigate)

## Gotchas
- One fixed embedding model per store; changing it needs `reembed`. Torch loads lazily; keep heavy imports out of module level.
- The venv path is hardcoded in the installed unit and in MCP clients. More in docs/ops.md.
- Ollama calls use `LIVING_LIBRARY_OLLAMA_TIMEOUT_S` (default 300 s).

## See also
docs/ops.md, docs/overview.md (how it works, status, layout), docs/setup.md, docs/search.md, docs/api-mcp.md, docs/hook.md, docs/DESIGN.md, HANDOFF.md
