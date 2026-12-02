"""Setup and portability: .env loading, store path resolution, Claude Code import, consoles."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import living_library.cli as cli
from living_library import db, settings

SRC = str(settings.REPO_ROOT / "src")


def _child_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LIVING_LIBRARY_", "AKASHIC_"))}
    env["PYTHONPATH"] = SRC
    env.update(extra)
    return env


def _print_db_path(cwd, **extra):
    return subprocess.run(
        [sys.executable, "-c", "from living_library import db; print(db.DB_PATH)"],
        cwd=cwd,
        env=_child_env(**extra),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout.strip()


def test_load_dotenv_sets_missing_keys_without_overriding(tmp_path, monkeypatch):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "# comment\n\nLL_TEST_A=plain\nexport LL_TEST_B='quoted value'\nLL_TEST_C=from-file\n"
        "not a setting\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LL_TEST_C", "already-set")
    for key in ("LL_TEST_A", "LL_TEST_B"):
        monkeypatch.delenv(key, raising=False)

    loaded = settings.load_dotenv(dotenv)

    assert loaded == ["LL_TEST_A", "LL_TEST_B"]
    assert os.environ["LL_TEST_A"] == "plain"
    assert os.environ["LL_TEST_B"] == "quoted value"
    assert os.environ["LL_TEST_C"] == "already-set"
    monkeypatch.delenv("LL_TEST_A")
    monkeypatch.delenv("LL_TEST_B")


def test_load_dotenv_missing_file_is_a_no_op(tmp_path):
    assert settings.load_dotenv(tmp_path / ".env") == []


def test_relative_db_path_resolves_against_repo_root(tmp_path):
    # Compare paths, not strings: on Windows expanduser output mixes / and \.
    resolve = settings.resolve_db_path
    assert Path(resolve("data/x.db")) == settings.REPO_ROOT / "data" / "x.db"
    assert Path(resolve(str(tmp_path / "x.db"))) == tmp_path / "x.db"
    assert Path(resolve("~/x.db")) == Path.home() / "x.db"
    assert resolve(":memory:") == ":memory:"


def test_relative_db_path_is_the_same_from_another_folder(tmp_path):
    printed = _print_db_path(tmp_path, LIVING_LIBRARY_DB_PATH="data/elsewhere.db")
    assert printed == str(settings.REPO_ROOT / "data" / "elsewhere.db")


def test_dotenv_in_current_folder_sets_the_store(tmp_path):
    store = tmp_path / "from-dotenv.db"
    (tmp_path / ".env").write_text(f"LIVING_LIBRARY_DB_PATH={store}\n", encoding="utf-8")
    assert _print_db_path(tmp_path) == str(store)


def test_dotenv_in_current_folder_only_sets_our_own_keys(tmp_path):
    store = tmp_path / "ours.db"
    (tmp_path / ".env").write_text(
        f"LIVING_LIBRARY_DB_PATH={store}\nOTHER_PROJECT_API_KEY=secret\n", encoding="utf-8"
    )
    code = (
        "import os; from living_library import db; "
        "print(db.DB_PATH); print(os.environ.get('OTHER_PROJECT_API_KEY'))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout.split()
    assert out == [str(store), "None"]


def test_load_dotenv_prefix_filter(tmp_path, monkeypatch):
    dotenv = tmp_path / ".env"
    dotenv.write_text("LIVING_LIBRARY_LL_X=1\nLL_FOREIGN_X=2\n", encoding="utf-8")
    for key in ("LIVING_LIBRARY_LL_X", "LL_FOREIGN_X"):
        monkeypatch.delenv(key, raising=False)
    assert settings.load_dotenv(dotenv, settings.OWN_PREFIXES) == ["LIVING_LIBRARY_LL_X"]
    assert "LL_FOREIGN_X" not in os.environ
    monkeypatch.delenv("LIVING_LIBRARY_LL_X")


def test_explicit_variable_beats_dotenv(tmp_path):
    (tmp_path / ".env").write_text("LIVING_LIBRARY_DB_PATH=/nope.db\n", encoding="utf-8")
    store = tmp_path / "explicit.db"
    assert _print_db_path(tmp_path, LIVING_LIBRARY_DB_PATH=str(store)) == str(store)


def test_init_prints_the_resolved_store(tmp_path):
    store = tmp_path / "printed.db"
    out = subprocess.run(
        [sys.executable, "-m", "living_library.cli", "init"],
        cwd=tmp_path,
        env=_child_env(LIVING_LIBRARY_DB_PATH=str(store)),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout
    assert str(store) in out
    assert store.exists()


def _session(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        {"type": "user", "message": {"role": "user", "content": text}},
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": f"Answer about {text}"}],
            },
        },
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")


def test_import_claude_code_folder_saves_main_sessions_idempotently(
    db_conn, tmp_path, monkeypatch, mock_embed
):
    monkeypatch.setenv("LIVING_LIBRARY_MIN_SESSION_CHARS", "0")
    projects = tmp_path / "projects" / "-home-me-Code"
    _session(projects / "aaa-111.jsonl", "the quokka migration plan")
    _session(projects / "bbb-222.jsonl", "sqlite backups")
    _session(projects / "aaa-111" / "subagents" / "agent-x1.jsonl", "a subagent")

    first = cli.import_claude_code(db_conn, str(tmp_path / "projects"))
    second = cli.import_claude_code(db_conn, str(tmp_path / "projects"))

    rows = db_conn.execute(
        "SELECT session_id, source, full_log FROM conversations ORDER BY session_id"
    ).fetchall()
    assert [r["session_id"] for r in rows] == ["aaa-111", "bbb-222"]
    assert {r["source"] for r in rows} == {"claude-code"}
    assert "quokka" in rows[0]["full_log"]
    assert first == {"saved": 2, "unchanged": 0, "skipped": 0, "failed": 0}
    assert second == {"saved": 0, "unchanged": 2, "skipped": 0, "failed": 0}


def test_import_claude_code_single_file_and_short_sessions(
    db_conn, tmp_path, monkeypatch, mock_embed
):
    monkeypatch.setenv("LIVING_LIBRARY_MIN_SESSION_CHARS", "10000")
    path = tmp_path / "ccc-333.jsonl"
    _session(path, "too short")
    assert cli.import_claude_code(db_conn, str(path))["skipped"] == 1
    assert db.list_conversations(db_conn) == []


def test_import_claude_code_cli_wiring(tmp_path, monkeypatch, capsys, mock_embed):
    store = str(tmp_path / "cli.db")
    real_connect, real_init = db.connect, db.init_db
    monkeypatch.setattr(db, "connect", lambda *a, **k: real_connect(store))
    monkeypatch.setattr(db, "init_db", lambda *a, **k: real_init(store))
    monkeypatch.setenv("LIVING_LIBRARY_MIN_SESSION_CHARS", "0")
    _session(tmp_path / "s" / "ddd-444.jsonl", "wired")
    monkeypatch.setattr(sys, "argv", ["living_library", "init"])
    cli.main()
    monkeypatch.setattr(
        sys, "argv", ["living_library", "import", "claude-code", str(tmp_path / "s")]
    )
    cli.main()
    assert "Imported 1 sessions" in capsys.readouterr().out


def test_console_is_reconfigured_to_utf8(monkeypatch):
    raw = io.BytesIO()
    narrow = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", narrow)
    cli._utf8_console()
    print("café \U0001f4da", file=sys.stdout)
    sys.stdout.flush()
    assert sys.stdout.encoding == "utf-8"
    # Windows writes the newline as \r\n; the encoding is what this test is about.
    assert raw.getvalue().decode("utf-8").replace("\r\n", "\n") == "café \U0001f4da\n"
