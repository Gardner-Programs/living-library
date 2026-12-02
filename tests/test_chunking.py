"""Section windowing, the v3 -> v4 migration, and the rechunk backfill."""

import sqlite3
import sys

import pytest

import living_library.cli as cli
from living_library import db
from living_library.chunking import build_chunks, split_sections, window_text
from living_library.migrations import LATEST_VERSION
from living_library.rechunk import plan_rechunk, rechunk_store


def short_summary(text):
    return text[:40]


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_short_text_is_one_window():
    assert window_text("hello there") == ["hello there"]
    assert window_text("x" * 1200) == ["x" * 1200]


def test_long_text_windows_overlap_and_cover_everything():
    text = words(600)
    windows = window_text(text)
    assert len(windows) > 1
    assert all(len(w) <= 1000 for w in windows)
    for left, right in zip(windows, windows[1:], strict=False):
        assert left.split()[-1] in right.split()[:40]
    joined = set(" ".join(windows).split())
    assert joined == set(text.split())


def test_windows_break_on_whitespace_not_mid_word():
    text = words(600, prefix="token")
    tokens = set(text.split())
    for window in window_text(text):
        assert set(window.split()) <= tokens


def test_unbroken_text_still_terminates():
    windows = window_text("x" * 5000)
    assert len(windows) >= 5
    assert "".join(windows).count("x") >= 5000


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        window_text("x" * 5000, size=100, overlap=100)


def test_sections_keep_turn_order_role_and_model():
    log = "User: short question\nAssistant [model=m1]: " + words(500)
    sections = split_sections(log)
    assert sections[0] == {
        "turn_index": 0,
        "part": 0,
        "role": "user",
        "model": None,
        "content": "short question",
    }
    tail = sections[1:]
    assert len(tail) > 1
    assert [s["part"] for s in tail] == list(range(len(tail)))
    assert {s["turn_index"] for s in tail} == {1}
    assert {s["role"] for s in tail} == {"assistant"}
    assert {s["model"] for s in tail} == {"m1"}


def test_unparsed_log_is_windowed_as_one_stream():
    log = "You are an autonomous engineer.\n" + words(500)
    sections = split_sections(log)
    assert len(sections) > 1
    assert {s["turn_index"] for s in sections} == {0}
    assert {s["role"] for s in sections} == {None}


def test_empty_log_has_no_sections():
    assert split_sections("   \n") == []


def test_build_chunks_summarizes_each_section():
    chunks = build_chunks("User: hi there friend\nAssistant: hello back", short_summary)
    assert [c["summary"] for c in chunks] == ["hi there friend", "hello back"]


def _v3_store(path):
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


def test_init_migrates_v3_chunks_and_keeps_ids(tmp_path):
    path = str(tmp_path / "old.db")
    _v3_store(path)
    db.init_db(path)
    conn = db.connect(path)
    rows = conn.execute(
        "SELECT id, turn_index, part, role, model FROM message_chunks ORDER BY id"
    ).fetchall()
    assert [tuple(r) for r in rows] == [(7, 0, 0, "user", None), (8, 1, 0, "assistant", "m")]
    assert db.get_meta(conn, "schema_version") == str(LATEST_VERSION)
    conn.close()
    db.init_db(path)  # idempotent


def test_fresh_store_records_latest_version(db_conn):
    assert db.get_meta(db_conn, "schema_version") == str(LATEST_VERSION)


def test_newer_store_version_is_refused(tmp_path):
    path = str(tmp_path / "new.db")
    db.init_db(path)
    conn = db.connect(path)
    db.set_meta(conn, "schema_version", str(LATEST_VERSION + 1))
    conn.close()
    with pytest.raises(RuntimeError, match="newer"):
        db.init_db(path)


def test_save_stores_windows_of_a_long_turn(db_conn, mock_embed):
    from living_library.ingest import save_conversation

    log = "User: tell me\nAssistant: " + words(400) + " needle-word " + words(400, "z")
    conv_id = save_conversation(db_conn, log, title="t")
    rows = db_conn.execute(
        "SELECT turn_index, part, content FROM message_chunks WHERE conversation_id = ? "
        "ORDER BY turn_index, part",
        (conv_id,),
    ).fetchall()
    assert len(rows) > 3
    assert all(len(r["content"]) <= 1200 for r in rows)
    assert any("needle-word" in r["content"] for r in rows)


def _insert_unchunked(conn, log):
    return db.insert_conversation(conn, "t", log)


def test_rechunk_missing_fills_unchunked_and_oversized_only(db_conn, monkeypatch):
    monkeypatch.setattr("living_library.rechunk.embed", lambda text: [0.1] * 384)
    plain = _insert_unchunked(db_conn, "User: a question here\nAssistant: an answer")
    big = _insert_unchunked(db_conn, "User: q\nAssistant: " + words(600))
    db.replace_message_chunks(
        db_conn, big, [{"turn_index": 0, "summary": "s", "content": words(600)}]
    )
    good = _insert_unchunked(db_conn, "User: fine")
    db.replace_message_chunks(
        db_conn, good, [{"turn_index": 0, "summary": "s", "content": "x", "embedding": [0.1] * 384}]
    )

    assert plan_rechunk(db_conn)["count"] == 2
    result = rechunk_store(db_conn, summarize=short_summary)

    assert result["count"] == 2
    assert result["backup"].exists()
    counts = dict(
        db_conn.execute(
            "SELECT conversation_id, count(*) FROM message_chunks GROUP BY conversation_id"
        ).fetchall()
    )
    assert counts[plain] == 2
    assert counts[big] > 2
    assert counts[good] == 1
    assert db.get_messages(db_conn, plain)[1]["role"] == "assistant"
    assert plan_rechunk(db_conn)["count"] == 0
    assert plan_rechunk(db_conn, missing_only=False)["count"] == 3


def test_cli_rechunk_with_yes(tmp_path, monkeypatch, capsys):
    store = str(tmp_path / "cli.db")
    real_connect, real_init = db.connect, db.init_db
    monkeypatch.setattr(db, "connect", lambda *a, **k: real_connect(store))
    monkeypatch.setattr(db, "init_db", lambda *a, **k: real_init(store))
    real_init(store)
    conn = real_connect(store)
    _insert_unchunked(conn, "User: something worth keeping\nAssistant: noted")
    conn.close()
    monkeypatch.setattr("living_library.summarizers.SUMMARIZER", "extractive")
    monkeypatch.setattr("living_library.rechunk.embed", lambda text: [0.1] * 384)
    monkeypatch.setattr(sys, "argv", ["living_library", "rechunk", "--yes"])
    cli.main()
    assert "Rechunked 1 conversations into 2 sections" in capsys.readouterr().out
