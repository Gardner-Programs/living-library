"""Search filters: source prefixes (include/exclude) and a since bound on created_at."""

from datetime import datetime, timedelta, timezone

import pytest

from living_library import db
from living_library.ingest import save_conversation
from living_library.search import parse_since, search


@pytest.fixture
def mixed_store(db_conn, mock_embed):
    ids = {}
    for source in ("claude-code", "fleet:groq", "fleet:codex", "gemini", "my_app"):
        ids[source] = save_conversation(
            db_conn, f"User: we discussed the pelican migration in {source}", "t", source
        )
    db_conn.execute(
        "UPDATE conversations SET created_at = '2020-01-01 00:00:00' WHERE id = ?", (ids["gemini"],)
    )
    db_conn.commit()
    return ids


def found(conn, **filters):
    return {row["id"] for row in search(conn, "pelican", 10, **filters)}


def test_no_filter_finds_everything(mixed_store, db_conn):
    assert found(db_conn) == set(mixed_store.values())


def test_sources_match_by_prefix(mixed_store, db_conn):
    assert found(db_conn, sources=["fleet:"]) == {
        mixed_store["fleet:groq"],
        mixed_store["fleet:codex"],
    }
    assert found(db_conn, sources=["claude-code", "gemini"]) == {
        mixed_store["claude-code"],
        mixed_store["gemini"],
    }


def test_exclude_sources_drops_fleet_runs(mixed_store, db_conn):
    assert found(db_conn, exclude_sources=["fleet:"]) == {
        mixed_store["claude-code"],
        mixed_store["gemini"],
        mixed_store["my_app"],
    }


def test_like_wildcards_in_a_source_are_literal(mixed_store, db_conn):
    assert found(db_conn, sources=["my_"]) == {mixed_store["my_app"]}
    assert found(db_conn, sources=["m%"]) == set()


def test_since_drops_older_conversations(mixed_store, db_conn):
    assert mixed_store["gemini"] not in found(db_conn, since="30d")
    assert mixed_store["gemini"] in found(db_conn, since="2019-12-31")


def test_filters_combine(mixed_store, db_conn):
    assert found(db_conn, sources=["gemini", "claude-code"], since="7d") == {
        mixed_store["claude-code"]
    }


def test_parse_since_forms():
    assert parse_since(None) is None and parse_since(" ") is None
    assert parse_since("2026-11-01") == "2026-11-01 00:00:00"
    week = datetime.strptime(parse_since("1w"), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    assert abs(datetime.now(timezone.utc) - timedelta(weeks=1) - week) < timedelta(minutes=1)
    with pytest.raises(ValueError, match="since"):
        parse_since("last tuesday")


def test_unfiltered_ids_are_none(db_conn):
    assert db.filter_conversation_ids(db_conn) is None
