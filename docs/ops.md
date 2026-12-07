# Living Library: running it and gotchas

- Shared MCP server: user unit `living-library-mcp` (deploy/living-library-mcp.service), `serve_mcp --http`
  on 127.0.0.1:8790/mcp. Other tools use it when up, else spawn stdio:
  `LIVING_LIBRARY_DB_PATH=<db> .venv/bin/python -m living_library.cli serve_mcp`.
- Usage: `cli usage --since 7d` reads the MCP call log (under the store folder, `logs/mcp-calls.jsonl`).
- Search eval: `cli eval <queries.local.json>`; the queries name real conversations, never commit them.
- Torch loads lazily (first semantic search); `search --keyword-only` / `semantic=False` never loads it.
  Keep heavy imports out of module level on the server path (tests/test_lazy_torch.py).
- One fixed embedding model per store (default all-MiniLM-L6-v2, 384 dims); changing
  `LIVING_LIBRARY_EMBEDDING_MODEL` requires `reembed`.
- The venv path is hardcoded in the installed `living-library-mcp` unit and in clients; recreate the venv
  and update them if the folder moves. If the MCP fails to connect, check the venv path and DB path first.
- `LIVING_LIBRARY_TITLER`: heuristic (default) or ollama:<model>. `LIVING_LIBRARY_OLLAMA_TIMEOUT_S` (default 300)
  bounds every Ollama request.
- Subagent final reports are saved by a `SubagentStop` hook (`cli claude-subagent-hook`) as their own rows
  (source `claude-code-subagent`, threaded to the parent). Backfill: `cli import claude-subagents <projects dir>`.
- Failed auto-saves are logged to `hook-errors.log` in the store folder (the hook's own output goes to /dev/null).
- After a schema change, run `rechunk --yes` if sections are missing; it backs up first. A long-running reader
  blocks its final write.
- Renamed from akashic-codex. The `akashic_codex` package is a deliberate shim (same modules) and `AKASHIC_*`
  env vars still work, so old hooks and configs do not break; use the new names in new code. DB files keep the
  `akashic.db` name on purpose.
- ruff.toml here is a copy of the shared workspace config (CI cannot reach it) plus FastAPI settings.
