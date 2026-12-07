# Living Library: auto-save hook for Claude Code

## Auto-save (Claude Code hook)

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

## Subagent reports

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
