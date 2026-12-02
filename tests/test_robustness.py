"""Robustness: waiting on a busy store, atomic resummarize, self-migrating saves, hook error log."""

import io
import sys
import threading
import time

import pytest

import living_library.cli as cli
from living_library import db, resummarize
from living_library.ingest import save_session
from living_library.migrations import LATEST_VERSION


def test_a_second_writer_waits_for_the_first_instead_of_failing(tmp_path):
    path = str(tmp_path / "busy.db")
    db.init_db(path)
    locked = threading.Event()

    def hold_the_write_lock():
        holder = db.connect(path)
        holder.execute("BEGIN IMMEDIATE")
        holder.execute("INSERT INTO store_meta (key, value) VALUES ('held', '1')")
        locked.set()
        time.sleep(0.5)
        holder.commit()
        holder.close()

    thread = threading.Thread(target=hold_the_write_lock)
    thread.start()
    locked.wait(5)
    writer = db.connect(path)
    db.set_meta(writer, "waited", "1")
    thread.join()
    assert db.get_meta(writer, "held") == "1"
    assert db.get_meta(writer, "waited") == "1"


def test_resummarize_failure_part_way_changes_nothing(db_conn, monkeypatch):
    ids = [db.insert_conversation(db_conn, f"t{i}", f"log {i}", summary="old") for i in range(3)]
    for conv_id in ids:
        db.insert_vector(db_conn, conv_id, [0.1] * 384)
    monkeypatch.setattr(resummarize, "summarize", lambda log: f"new summary of {log}")
    monkeypatch.setattr(resummarize, "embed", lambda text: [0.2] * 384)
    real_write = db.write_vector
    calls = []

    def fail_on_second(conn, conv_id, vector):
        calls.append(conv_id)
        if len(calls) == 2:
            raise RuntimeError("disk full")
        real_write(conn, conv_id, vector)

    monkeypatch.setattr(db, "write_vector", fail_on_second)

    with pytest.raises(RuntimeError, match="disk full"):
        resummarize.resummarize_store(db_conn, empty_only=False)

    summaries = {row[0] for row in db_conn.execute("SELECT summary FROM conversations")}
    assert summaries == {"old"}


def test_save_session_migrates_an_old_store_opened_with_connect_only(
    tmp_path, mock_embed, v3_store
):
    path = str(tmp_path / "old.db")
    v3_store(path)
    conn = db.connect(path)
    save_session(conn, "fleet-run-1", "User: a question\nAssistant: an answer", source="fleet:x")
    assert db.get_meta(conn, "schema_version") == str(LATEST_VERSION)
    assert conn.execute("SELECT count(*) FROM message_chunks WHERE part = 0").fetchone()[0] >= 2


def test_failed_hook_is_recorded_in_the_hook_log(tmp_path, monkeypatch):
    log = tmp_path / "hook-errors.log"
    monkeypatch.setenv("LIVING_LIBRARY_HOOK_LOG", str(log))
    monkeypatch.setattr(sys, "stdin", io.StringIO("not json"))
    monkeypatch.setattr(sys, "argv", ["living_library", "claude-hook"])
    with pytest.raises(SystemExit):
        cli.main()
    line = log.read_text(encoding="utf-8")
    assert "JSONDecodeError" in line and line.endswith("\n")


def test_hook_log_rotates_when_large(tmp_path, monkeypatch):
    log = tmp_path / "hook-errors.log"
    log.write_text("x" * (cli.HOOK_LOG_MAX_BYTES + 1), encoding="utf-8")
    monkeypatch.setenv("LIVING_LIBRARY_HOOK_LOG", str(log))
    cli.log_hook_error(RuntimeError("boom"))
    assert (tmp_path / "hook-errors.log.1").exists()
    assert "RuntimeError: boom" in log.read_text(encoding="utf-8")


def test_other_commands_do_not_write_the_hook_log(tmp_path, monkeypatch):
    log = tmp_path / "hook-errors.log"
    monkeypatch.setenv("LIVING_LIBRARY_HOOK_LOG", str(log))
    monkeypatch.setattr(sys, "argv", ["living_library", "show", "1"])
    monkeypatch.setattr(db, "connect", lambda *a, **k: (_ for _ in ()).throw(OSError("nope")))
    with pytest.raises(SystemExit):
        cli.main()
    assert not log.exists()
