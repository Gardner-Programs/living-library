"""Section-level search and scrolling: chunks_fts, chunk_vectors, fused search, read_sections."""

import sqlite3

import pytest
import sqlite_vec

from living_library import db, reembed
from living_library.ingest import save_conversation, save_session
from living_library.migrations import LATEST_VERSION
from living_library.search import search
from living_library.sections import read_sections


def filler(n, prefix):
    return " ".join(f"{prefix}{i}" for i in range(n))


def long_session(keyword="quokkaplan"):
    turns = []
    for i in range(12):
        body = filler(60, f"t{i}w")
        if i == 7:
            body += f" the {keyword} lives here"
        turns.append(f"{'User' if i % 2 == 0 else 'Assistant'}: {body}")
    return "\n".join(turns)


def count(conn, table):
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_rare_keyword_deep_in_a_session_is_found_with_its_section(db_conn, mock_embed):
    conv_id = save_conversation(db_conn, long_session(), title="Weekly planning")
    save_conversation(db_conn, "User: unrelated chat about lunch options today", title="Lunch")

    results = search(db_conn, "quokkaplan")

    assert results[0]["id"] == conv_id
    hit = results[0]
    assert "[quokkaplan]" in hit["snippet"]
    assert hit["position"] == 8 and hit["of"] == 12
    assert db.get_message_chunk(db_conn, hit["chunk_id"])["turn_index"] == 7


def test_conversation_fts_ranks_by_relevance(db_conn):
    db.insert_conversation(db_conn, "noise", "x", summary="alpha once among many other words here")
    best = db.insert_conversation(db_conn, "alpha alpha", "x", summary="alpha alpha alpha")
    assert db.search_fts(db_conn, "alpha", 5)[0]["id"] == best


def test_resave_reuses_vectors_of_unchanged_sections(db_conn, monkeypatch):
    calls = []

    def counting_embed(text):
        calls.append(text)
        return [0.1] * 384

    summarized = []
    monkeypatch.setattr("living_library.ingest.embed", counting_embed)
    monkeypatch.setattr(
        "living_library.ingest.summarize", lambda text: summarized.append(text) or text[:30]
    )
    log = "User: first question about the store\nAssistant: first answer about the store"
    save_session(db_conn, "s1", log)
    first = len(calls)
    save_session(db_conn, "s1", log + "\nUser: a brand new follow-up question")
    # One summary embedding plus only the new section; old section summaries are kept.
    assert len(calls) - first == 2
    assert summarized[-2:] == [
        log + "\nUser: a brand new follow-up question",
        "a brand new follow-up question",
    ]
    assert count(db_conn, "chunk_vectors") == count(db_conn, "message_chunks") == 3


def test_replacing_sections_drops_their_old_vectors(db_conn, mock_embed):
    conv_id = save_conversation(db_conn, long_session(), title="t")
    assert count(db_conn, "chunk_vectors") == 12
    db.replace_message_chunks(db_conn, conv_id, [{"turn_index": 0, "summary": "s", "content": "c"}])
    assert count(db_conn, "chunk_vectors") == 0
    assert db.search_chunks_fts(db_conn, "quokkaplan") == []


def test_migration_5_indexes_existing_sections(tmp_path):
    path = str(tmp_path / "v4.db")
    db.init_db(path)
    conn = db.connect(path)
    conv_id = db.insert_conversation(conn, "t", "User: hello")
    conn.executescript(
        "DROP TABLE chunks_fts; DROP TABLE chunk_vectors;"
        "DROP TRIGGER message_chunks_ai; DROP TRIGGER message_chunks_ad;"
        "DROP TRIGGER message_chunks_au;"
    )
    conn.execute(
        "INSERT INTO message_chunks (conversation_id, turn_index, summary, content) "
        "VALUES (?, 0, 's', 'an ocelot appears')",
        (conv_id,),
    )
    db.set_meta(conn, "schema_version", "4")
    conn.commit()
    conn.close()

    db.init_db(path)

    conn = db.connect(path)
    assert [r["conversation_id"] for r in db.search_chunks_fts(conn, "ocelot")] == [conv_id]
    assert db.get_meta(conn, "schema_version") == str(LATEST_VERSION)
    assert count(conn, "chunk_vectors") == 0
    conn.close()


@pytest.fixture
def sections(db_conn, mock_embed):
    conv_id = save_conversation(db_conn, long_session(), title="t")
    return [row["id"] for row in db.list_sections(db_conn, conv_id)]


def test_read_sections_returns_hit_and_neighbours_in_order(db_conn, sections):
    result = read_sections(db_conn, sections[5], older=2, newer=1)
    assert [s["id"] for s in result["sections"]] == sections[3:7]
    assert [s["position"] for s in result["sections"]] == [4, 5, 6, 7]
    assert result["older_id"] == sections[2]
    assert result["newer_id"] == sections[7]
    assert result["of"] == 12
    assert result["truncated"] is False
    assert result["sections"][0]["role"] == "assistant"


def test_read_sections_cursors_are_null_at_either_end(db_conn, sections):
    first = read_sections(db_conn, sections[0], older=3)
    assert first["older_id"] is None and [s["id"] for s in first["sections"]] == sections[:1]
    last = read_sections(db_conn, sections[-1], newer=3)
    assert last["newer_id"] is None and [s["id"] for s in last["sections"]] == sections[-1:]


def test_char_cap_trims_far_neighbours_but_never_the_hit(db_conn, sections):
    hit = db.get_message_chunk(db_conn, sections[5])
    result = read_sections(db_conn, sections[5], older=3, newer=3, max_chars=len(hit["content"]))
    assert [s["id"] for s in result["sections"]] == [sections[5]]
    assert result["truncated"] is True
    assert result["older_id"] == sections[4] and result["newer_id"] == sections[6]

    tiny = read_sections(db_conn, sections[5], max_chars=1)
    assert [s["id"] for s in tiny["sections"]] == [sections[5]]
    assert tiny["truncated"] is False


def test_paging_from_cursors_has_no_gaps_or_repeats(db_conn, sections):
    seen = []
    result = read_sections(db_conn, sections[6], newer=1)
    seen += [s["id"] for s in result["sections"]]
    cursor = result["older_id"]
    while cursor is not None:
        page = read_sections(db_conn, cursor, older=2)
        seen = [s["id"] for s in page["sections"]] + seen
        cursor = page["older_id"]
    cursor = result["newer_id"]
    while cursor is not None:
        page = read_sections(db_conn, cursor, newer=2)
        seen += [s["id"] for s in page["sections"]]
        cursor = page["newer_id"]
    assert seen == sections


def test_read_sections_rejects_unknown_and_negative(db_conn, sections):
    assert read_sections(db_conn, 999999) is None
    with pytest.raises(ValueError):
        read_sections(db_conn, sections[0], older=-1)


def test_reembed_rebuilds_section_vectors_at_the_new_dimension(db_conn, mock_embed, monkeypatch):
    save_conversation(db_conn, long_session(), title="t")
    monkeypatch.setattr(reembed, "embed", lambda text: [0.5] * 8)
    result = reembed.reembed_store(db_conn)
    assert result["sections"] == 12
    row = db_conn.execute("SELECT embedding FROM chunk_vectors LIMIT 1").fetchone()
    assert row["embedding"] == sqlite_vec.serialize_float32([0.5] * 8)


def test_chunk_vectors_follow_the_recorded_dimension_on_migration(tmp_path):
    path = str(tmp_path / "dim.db")
    db.init_db(path)
    conn = db.connect(path)
    conn.executescript("DROP TABLE chunks_fts; DROP TABLE chunk_vectors;")
    db.set_meta(conn, "schema_version", "4")
    db.set_meta(conn, "embedding_dim", "8")
    conn.close()
    db.init_db(path)
    conn = db.connect(path)
    conn.execute(
        "INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (1, ?)",
        (sqlite_vec.serialize_float32([0.1] * 8),),
    )
    with pytest.raises(sqlite3.OperationalError):
        conn.execute(
            "INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (2, ?)",
            (sqlite_vec.serialize_float32([0.1] * 384),),
        )
    conn.close()


def test_exact_keyword_hit_beats_conversations_only_near_in_both_vector_lists(
    db_conn, mock_embed, monkeypatch
):
    ids = [db.insert_conversation(db_conn, f"c{i}", "x", summary="s") for i in range(8)]
    keyword_only, near_everywhere = ids[0], ids[1:]

    monkeypatch.setattr(db, "search_fts", lambda *a: [])
    monkeypatch.setattr(
        db,
        "search_chunks_fts",
        lambda *a: [{"chunk_id": 1, "conversation_id": keyword_only, "snippet": "[word]"}],
    )
    monkeypatch.setattr(
        db,
        "search_vectors",
        lambda *a: [{"conversation_id": i, "distance": 0.9} for i in near_everywhere],
    )
    monkeypatch.setattr(
        db,
        "search_chunk_vectors",
        lambda *a: [
            {"chunk_id": 100 + i, "conversation_id": i, "distance": 0.9} for i in near_everywhere
        ],
    )
    monkeypatch.setattr(db, "section_position", lambda *a: (1, 1))

    assert search(db_conn, "word", 5)[0]["id"] == keyword_only
