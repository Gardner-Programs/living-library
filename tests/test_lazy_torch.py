"""Torch loads only when a semantic search needs it, and one HTTP server can serve every window.

Each check runs in a fresh subprocess, because this test process may already
have imported torch through other tests.
"""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[1] / "src")


def run_py(code: str, tmp_path: Path, timeout: int = 300) -> dict:
    """Run code in a fresh interpreter against a temp store; return the JSON it prints last."""
    env = {
        **os.environ,
        "PYTHONPATH": SRC,
        "LIVING_LIBRARY_DB_PATH": str(tmp_path / "lazy.db"),
        "LIVING_LIBRARY_NO_DOTENV": "1",
    }
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


HEAVY = ("torch", "sentence_transformers", "transformers")
LOADED = f"[m for m in {HEAVY!r} if m in sys.modules]"


def test_importing_the_mcp_server_does_not_load_torch(tmp_path):
    result = run_py(
        f"import sys, json; import living_library.mcp_server; print(json.dumps({LOADED}))",
        tmp_path,
    )
    assert result == []


def test_keyword_only_search_never_loads_torch(tmp_path):
    code = f"""
import sys, json
from living_library import db
from living_library.search import search
db.init_db()
conn = db.connect()
conn.execute("INSERT INTO conversations (title, summary, full_log, source) VALUES "
             "('Zanzibar router notes', 'zanzibar router setup', 'User: zanzibar', 'test')")
conn.commit()
rows = search(conn, "zanzibar", semantic=False)
print(json.dumps({{"loaded": {LOADED}, "titles": [r["title"] for r in rows]}}))
"""
    result = run_py(code, tmp_path)
    assert result["loaded"] == []
    assert result["titles"] == ["Zanzibar router notes"]


def test_semantic_search_loads_the_model_on_demand(tmp_path):
    code = f"""
import sys, json
from living_library import db
from living_library.ingest import save_conversation
from living_library.search import search
db.init_db()
conn = db.connect()
save_conversation(conn, "User: how do I keep my sourdough starter alive? "
                  "Assistant: feed it flour and water daily.", "Sourdough starter care", "test")
before = {LOADED}
rows = search(conn, "keeping a sourdough culture healthy")
print(json.dumps({{"before": before, "after": {LOADED},
                   "hits": [(r["title"], r["matched"]) for r in rows]}}))
"""
    result = run_py(code, tmp_path)
    assert "torch" in result["after"]
    assert any(t == "Sourdough starter care" and "semantic" in m for t, m in result["hits"])


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(sys.platform == "win32", reason="process memory read from /proc")
def test_shared_http_server_answers_two_clients_and_stays_light(tmp_path):
    port = _free_port()
    env = {
        **os.environ,
        "PYTHONPATH": SRC,
        "LIVING_LIBRARY_DB_PATH": str(tmp_path / "http.db"),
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
                assert time.time() < deadline, "HTTP MCP server did not start"
                assert server.poll() is None, "HTTP MCP server exited"
                time.sleep(0.2)
        code = f"""
import json, anyio
from mcp import Client

async def one():
    async with Client("http://127.0.0.1:{port}/mcp") as c:
        r = await c.call_tool("search_memory", {{"query": "anything", "semantic": False}})
        return r.is_error

async def main():
    return [await one(), await one()]

print(json.dumps(anyio.run(main)))
"""
        assert run_py(code, tmp_path, timeout=120) == [False, False]
        rss_kb = next(
            int(line.split()[1])
            for line in Path(f"/proc/{server.pid}/status").read_text().splitlines()
            if line.startswith("VmRSS")
        )
        assert rss_kb < 250_000, f"idle server holds {rss_kb // 1024} MB; torch loaded?"
    finally:
        server.terminate()
        server.wait(timeout=10)
