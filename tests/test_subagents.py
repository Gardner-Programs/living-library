"""Subagent reports: adapter extraction, the SubagentStop hook, and backfill import."""

import io
import json
import sys

import pytest

import living_library.cli as cli
from living_library import db
from living_library.adapters import claude_subagent_report


@pytest.fixture
def cli_db(tmp_path, monkeypatch, mock_embed):
    """Point the CLI's db.connect / db.init_db at a throwaway file db."""
    dbfile = str(tmp_path / "cli.db")
    real_connect = db.connect
    real_init = db.init_db
    monkeypatch.setattr(db, "connect", lambda *a, **k: real_connect(dbfile))
    monkeypatch.setattr(db, "init_db", lambda *a, **k: real_init(dbfile))
    return dbfile


def run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["living_library", *argv])
    cli.main()


TASK = "Check the store page and report the price."
REPORT = "The page is behind a bot check, so the price could not be read."


def write_agent(folder, agent_id="abc123", handback=True):
    """Write a subagent transcript + meta.json the way Claude Code lays them out."""
    folder.mkdir(parents=True, exist_ok=True)
    final = (
        {"type": "tool_use", "name": "SubagentHandback", "input": {"message": REPORT}}
        if handback
        else {"type": "text", "text": REPORT}
    )
    lines = [
        {"type": "user", "message": {"role": "user", "content": TASK}},
        {
            "type": "user",
            "message": {"role": "user", "content": "<system-reminder>noise</system-reminder>"},
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "model": "m1",
                "content": [{"type": "text", "text": "Looking."}],
            },
        },
        {"type": "assistant", "message": {"role": "assistant", "model": "m1", "content": [final]}},
    ]
    path = folder / f"agent-{agent_id}.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    (folder / f"agent-{agent_id}.meta.json").write_text(
        json.dumps({"agentType": "web-fetch", "description": "Check store price"}),
        encoding="utf-8",
    )
    return path


def test_adapter_reads_handback_report(tmp_path):
    report = claude_subagent_report(str(write_agent(tmp_path)))
    assert report["task"] == TASK
    assert report["report"] == REPORT
    assert report["agent_type"] == "web-fetch"
    assert report["full_log"] == f"User: {TASK}\nAssistant [model=m1]: {REPORT}"


def test_adapter_falls_back_to_last_text(tmp_path):
    report = claude_subagent_report(str(write_agent(tmp_path, handback=False)))
    assert report["report"] == REPORT


def stdin(monkeypatch, payload):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))


def test_subagent_hook_saves_report_linked_to_parent(cli_db, monkeypatch, tmp_path):
    run(monkeypatch, "init")
    monkeypatch.setattr("living_library.summarizers.summarize", lambda log: log[:80])
    session = tmp_path / "sess1"
    agent = write_agent(session / "subagents")
    stdin(
        monkeypatch,
        {"session_id": "sess1", "agent_id": "abc123", "agent_transcript_path": str(agent)},
    )
    run(monkeypatch, "claude-subagent-hook")

    conn = db.connect()
    row = conn.execute("SELECT * FROM conversations").fetchone()
    assert row["session_id"] == "sess1/agent-abc123"
    assert row["source"] == "claude-code-subagent"
    assert row["thread_id"] == "sess1"
    assert row["title"] == "Subagent (web-fetch): Check store price"
    assert REPORT in row["full_log"]

    # The parent session saved afterwards joins the same thread.
    monkeypatch.setenv("LIVING_LIBRARY_MIN_SESSION_CHARS", "0")
    monkeypatch.setattr(cli, "claude_transcript_to_log", lambda _p: "User: parent session text")
    stdin(monkeypatch, {"session_id": "sess1", "transcript_path": str(tmp_path / "sess1.jsonl")})
    run(monkeypatch, "claude-hook")
    parent = conn.execute("SELECT thread_id FROM conversations WHERE session_id='sess1'").fetchone()
    assert parent["thread_id"] == "sess1"


def test_subagent_hook_derives_path_from_parent_transcript(cli_db, monkeypatch, tmp_path):
    run(monkeypatch, "init")
    monkeypatch.setattr("living_library.summarizers.summarize", lambda log: log[:80])
    write_agent(tmp_path / "sess2" / "subagents", agent_id="x9")
    stdin(
        monkeypatch,
        {"session_id": "sess2", "agent_id": "x9", "transcript_path": str(tmp_path / "sess2.jsonl")},
    )
    run(monkeypatch, "claude-subagent-hook")
    assert db.connect().execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 1


def test_import_subagents_is_idempotent(cli_db, monkeypatch, tmp_path, capsys):
    run(monkeypatch, "init")
    monkeypatch.setattr("living_library.summarizers.summarize", lambda log: log[:80])
    write_agent(tmp_path / "proj" / "sessA" / "subagents", agent_id="a1")
    write_agent(tmp_path / "proj" / "sessB" / "subagents", agent_id="b1")
    run(monkeypatch, "import", "claude-subagents", str(tmp_path / "proj"))
    assert "Imported 2 subagent reports" in capsys.readouterr().out
    run(monkeypatch, "import", "claude-subagents", str(tmp_path / "proj"))
    assert "Imported 0 subagent reports (2 unchanged" in capsys.readouterr().out
