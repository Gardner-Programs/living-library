"""MCP call log: one well-formed line per tool call, never breaking a call; usage summary."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from tests.test_mcp import mcp_store  # noqa: F401 - fixture

from living_library import usage
from living_library.mcp_server import (
    get_conversation,
    get_conversation_context,
    get_message,
    read_sections,
    search_memory,
)

KEYS = {"ts", "tool", "args", "ids", "results", "chars", "ms", "error", "session"}


@pytest.fixture
def call_log(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "mcp-calls.jsonl"
    monkeypatch.setenv("LIVING_LIBRARY_CALL_LOG", str(path))
    return path


def lines(path: Path) -> list[dict]:
    return [json.loads(raw) for raw in path.read_text(encoding="utf-8").splitlines()]


def test_each_tool_writes_one_well_formed_line(mcp_store, call_log):  # noqa: F811
    hits = search_memory("recipe")
    conv_id, chunk_id = hits[0]["id"], hits[0]["chunk_id"]
    get_conversation(conv_id)
    read_sections(chunk_id)
    get_message(chunk_id)
    get_conversation_context(conv_id)

    logged = lines(call_log)
    assert [ln["tool"] for ln in logged] == [
        "search_memory",
        "get_conversation",
        "read_sections",
        "get_message",
        "get_conversation_context",
    ]
    for ln in logged:
        assert set(ln) == KEYS
        assert ln["error"] is False and ln["chars"] > 0 and ln["ms"] >= 0
    search = logged[0]
    assert search["args"]["query"] == "recipe"
    assert search["results"] == len(hits)
    assert conv_id in search["ids"]["conversation"]
    assert chunk_id in search["ids"]["chunk"]


def test_failed_call_is_logged_as_error(mcp_store, call_log):  # noqa: F811
    with pytest.raises(ValueError):
        get_conversation(999_999)
    (ln,) = lines(call_log)
    assert ln["error"] is True and ln["error_type"] == "ValueError" and ln["results"] == 0


def test_unwritable_log_does_not_break_the_call(mcp_store, tmp_path, monkeypatch):  # noqa: F811
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setenv("LIVING_LIBRARY_CALL_LOG", str(blocker / "mcp-calls.jsonl"))
    assert search_memory("recipe")


def test_log_queries_off_records_a_hash(mcp_store, call_log, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LIVING_LIBRARY_LOG_QUERIES", "0")
    search_memory("recipe")
    (ln,) = lines(call_log)
    assert ln["args"]["query"].startswith("sha256:") and "recipe" not in json.dumps(ln)


def test_context_is_capped(mcp_store):  # noqa: F811
    conv_id = search_memory("recipe")[0]["id"]
    full = get_conversation_context(conv_id, max_chars=100_000)
    assert full["truncated"] is False
    capped = get_conversation_context(conv_id, max_chars=10)
    assert capped["truncated"] is True
    assert sum(len(t["content"]) for t in capped["recent_turns"]) <= 10 + len(" [...]")
    assert capped["recent_turns"], "the newest turn is cut, never dropped"


def test_summary_counts_followups_misses_and_sessions():
    def ln(sec, tool, args, ids=None, results=1, chars=100, session="a"):
        return {
            "ts": f"2026-12-02T10:00:{sec:02d}.000+00:00",
            "tool": tool,
            "args": args,
            "ids": ids or {},
            "results": results,
            "chars": chars,
            "ms": 1,
            "error": False,
            "session": session,
        }

    log = [
        ln(0, "search_memory", {"query": "found"}, {"conversation": [7], "chunk": [70]}),
        ln(1, "read_sections", {"chunk_id": 70}, chars=5000),
        ln(2, "search_memory", {"query": "ignored"}, {"conversation": [8]}),
        ln(3, "search_memory", {"query": "nothing"}, results=0),
        # Another window fetching 8 does not count as a follow-up of session a's search.
        ln(4, "get_conversation", {"conv_id": 8}, chars=40000, session="b"),
    ]
    s = usage.summarize(log, top=2)
    assert s["searches"] == 3 and s["searches_followed_up"] == 1
    assert [r["what"] for r in s["searches_empty"]] == ["nothing"]
    assert [r["what"] for r in s["searches_not_followed_up"]] == ["ignored"]
    assert [r["chars"] for r in s["biggest_calls"]] == [40000, 5000]
    assert s["sessions"]["b"] == {"calls": 1, "chars": 40000}
    assert "Searches: 3" in usage.format_summary(s)


def test_usage_cli_reads_the_log(tmp_path):
    log = tmp_path / "calls.jsonl"
    log.write_text(
        json.dumps(
            {
                "ts": "2026-12-02T10:00:00.000+00:00",
                "tool": "search_memory",
                "args": {"query": "q"},
                "ids": {},
                "results": 0,
                "chars": 2,
                "ms": 1,
                "error": False,
                "session": None,
            }
        )
        + "\n"
    )
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {
        **os.environ,
        "PYTHONPATH": src,
        "LIVING_LIBRARY_CALL_LOG": str(log),
        "LIVING_LIBRARY_DB_PATH": str(tmp_path / "x.db"),
        "LIVING_LIBRARY_NO_DOTENV": "1",
    }
    out = subprocess.run(
        [sys.executable, "-m", "living_library.cli", "usage"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "1 calls" in out and "Empty searches" in out


def test_http_server_logs_the_client_session_header(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path / "calls.jsonl"
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {
        **os.environ,
        "PYTHONPATH": src,
        "LIVING_LIBRARY_DB_PATH": str(tmp_path / "http.db"),
        "LIVING_LIBRARY_CALL_LOG": str(log),
        "LIVING_LIBRARY_NO_DOTENV": "1",
    }
    server = subprocess.Popen(
        [sys.executable, "-m", "living_library.cli", "serve_mcp", "--http", "--port", str(port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 60
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert time.time() < deadline and server.poll() is None
                time.sleep(0.2)
        code = f"""
import anyio
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

async def main():
    http = create_mcp_http_client(headers={{"X-Client-Session": "window-7"}})
    async with Client(streamable_http_client("http://127.0.0.1:{port}/mcp", http_client=http)) as c:
        await c.call_tool("search_memory", {{"query": "anything", "semantic": False}})

anyio.run(main)
"""
        subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)
        (ln,) = lines(log)
        assert ln["tool"] == "search_memory" and ln["session"] == "window-7"
    finally:
        server.terminate()
        server.wait(timeout=10)
