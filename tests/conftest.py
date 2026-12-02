"""Shared pytest fixtures, auto-discovered for every test in this directory."""

import os

# Keep a developer's .env (which may point at their real store) out of the test run.
os.environ.setdefault("LIVING_LIBRARY_NO_DOTENV", "1")

import pytest  # noqa: E402

from living_library import db  # noqa: E402
from living_library.db import connect, init_db, insert_conversation, insert_vector  # noqa: E402
from living_library.embeddings import embed  # noqa: E402
from living_library.ingest import save_conversation  # noqa: E402

EMBED_DIM = 384  # all-MiniLM-L6-v2 / the FLOAT[384] in schema.sql


@pytest.fixture(autouse=True)
def _private_call_log(tmp_path, monkeypatch):
    """Send MCP call-log lines to a temp file, never next to a real store."""
    if "LIVING_LIBRARY_CALL_LOG" not in os.environ:
        monkeypatch.setenv("LIVING_LIBRARY_CALL_LOG", str(tmp_path / "mcp-calls.jsonl"))


def fake_embed(text: str) -> list[float]:
    return [0.1] * EMBED_DIM


@pytest.fixture
def mock_embed(monkeypatch):
    """Replace ingest and search embeddings with a deterministic test vector."""
    monkeypatch.setattr("living_library.ingest.embed", fake_embed)
    monkeypatch.setattr("living_library.search.embed", fake_embed)
    return fake_embed


@pytest.fixture
def db_conn(tmp_path):
    """A fresh, initialized, vector-capable connection, closed after the test."""
    db_path = str(tmp_path / "test.db")
    init_db(db_path)
    conn = connect(db_path)
    yield conn
    conn.close()


@pytest.fixture
def seeded_conn(db_conn):
    """db_conn pre-loaded with a few conversations and their embeddings."""
    rows = [
        ("Debugging a segfault in C", "..."),
        ("Best pasta recipes for dinner", "..."),
        ("Fixing memory corruption in C++", "..."),
    ]
    for title, log in rows:
        cid = insert_conversation(db_conn, title, log)
        insert_vector(db_conn, cid, embed(title))
    return db_conn


def _make_v3_store(path):
    """Write a schema-version-3 store (pre-windowing) with one conversation and two chunks."""
    import sqlite3

    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, summary TEXT,
            source TEXT, summarizer TEXT, created_at TEXT NOT NULL DEFAULT (datetime('now')),
            session_id TEXT, thread_id TEXT, full_log TEXT NOT NULL);
        CREATE UNIQUE INDEX conversations_session_id ON conversations(session_id);
        CREATE TABLE store_meta (key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL);
        CREATE TABLE messages (conversation_id INTEGER NOT NULL, turn_index INTEGER NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL, model TEXT,
            PRIMARY KEY (conversation_id, turn_index));
        CREATE TABLE message_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            turn_index INTEGER NOT NULL, summary TEXT NOT NULL, content TEXT NOT NULL,
            UNIQUE (conversation_id, turn_index));
        INSERT INTO conversations (id, title, full_log) VALUES (1, 't', 'User: a\nAssistant: b');
        INSERT INTO messages VALUES (1, 0, 'user', 'a', NULL), (1, 1, 'assistant', 'b', 'm');
        INSERT INTO message_chunks (id, conversation_id, turn_index, summary, content)
            VALUES (7, 1, 0, 'a', 'a'), (8, 1, 1, 'b', 'b');
        """
    )
    conn.commit()
    conn.close()


@pytest.fixture
def v3_store():
    """Factory that writes an old (v3) store at a path, for migration tests."""
    return _make_v3_store


DUMMY_CONVERSATIONS = [
    {
        "full_log": "User: SQLite or Postgres? Assistant: SQLite for local single-user.",
        "title": "SQLite vs Postgres for local-first",
        "source": "claude",
    },
    {
        "full_log": "User: quick pasta recipe? Assistant: aglio e olio with garlic, oil.",
        "title": "Quick aglio e olio recipe",
        "source": "ollama",
    },
]


@pytest.fixture
def mcp_store(tmp_path, monkeypatch, mock_embed):
    """Point the MCP tools at a fresh, pre-seeded temp db instead of the real store."""
    db_path = str(tmp_path / "mcp.db")
    db.init_db(db_path)

    # The tools call db.connect() with no args. Redirect it to the temp db, and
    # hand back a fresh connection per call so a tool closing one (it does, in a
    # finally) does not break a later call in the same test.
    real_connect = db.connect
    monkeypatch.setattr(db, "connect", lambda *a, **k: real_connect(db_path))

    seed = real_connect(db_path)
    for c in DUMMY_CONVERSATIONS:
        save_conversation(seed, c["full_log"], c["title"], c["source"])
    seed.close()
    return db_path
