"""Shared pytest fixtures, auto-discovered for every test in this directory."""

import os

# Keep a developer's .env (which may point at their real store) out of the test run.
os.environ.setdefault("LIVING_LIBRARY_NO_DOTENV", "1")

import pytest  # noqa: E402

from living_library.db import connect, init_db, insert_conversation, insert_vector  # noqa: E402
from living_library.embeddings import embed  # noqa: E402

EMBED_DIM = 384  # all-MiniLM-L6-v2 / the FLOAT[384] in schema.sql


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
