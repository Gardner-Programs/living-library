# Living Library: setup, CLI and titles

```bash
uv sync --locked
cp .env.example .env
```

On Windows (PowerShell):

```powershell
uv sync --locked
copy .env.example .env
```

`uv sync` creates `.venv` and installs the exact locked versions (install uv from https://docs.astral.sh/uv/). Call the venv's interpreter directly: `.venv/bin/python` on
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

`pyproject.toml` keeps direct dependencies within supported major-version
ranges; `uv.lock` pins the tested versions and CI installs from it. Refresh with
`uv lock --upgrade` and run `./check` (or the tests) before committing the new lock.

## CLI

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

## Titles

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
