"""MCP tests: exercise the tool functions directly over a temp database.

The @mcp.tool() decorator returns the plain function, so the tools can be called
like ordinary functions, no protocol or transport harness needed. The tools call
db.connect() with no arguments (which points at the real default store), so the
fixture redirects db.connect at a throwaway temp database for isolation and
reuses the mock_embed fixture from conftest to stay offline and fast.
"""

import pytest

from living_library import db
from living_library.ingest import save_conversation
from living_library.mcp_server import (
    get_conversation,
    get_conversation_context,
    get_message,
    read_sections,
    search_memory,
)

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


def test_search_memory_returns_lightweight_rows(mcp_store):
    results = search_memory("database")
    assert isinstance(results, list) and results
    for row in results:
        assert {"id", "title", "summary"} <= set(row)
        assert set(row) <= {
            *("id", "title", "summary", "chunk_id", "snippet", "position", "of"),
            *("score", "matched", "weak"),
        }
        assert "full_log" not in row


def test_search_memory_finds_relevant_conversation(mcp_store):
    results = search_memory("recipe")
    assert any("aglio e olio" in row["title"] for row in results)


def test_get_conversation_returns_full_record(mcp_store):
    convo = get_conversation(1)
    assert isinstance(convo, dict)
    assert convo["id"] == 1
    assert convo["title"] == "SQLite vs Postgres for local-first"
    assert "full_log" in convo and convo["full_log"]


def test_get_conversation_missing_id_raises(mcp_store):
    with pytest.raises(ValueError):
        get_conversation(999)


def test_context_and_message_tools_retrieve_turn_by_id(mcp_store, monkeypatch):
    monkeypatch.setattr(
        "living_library.ingest.summarize", lambda _text: "A conversation about a marker."
    )
    conn = db.connect(mcp_store)
    conv_id = save_conversation(
        conn,
        "User: Secret marker indigo-raven-418.\n"
        "Assistant: The marker is indigo-raven-418.\n"
        "User: Later question about formatting.\n"
        "Assistant: Use short paragraphs.",
        "Marker",
    )
    conn.close()

    context = get_conversation_context(conv_id, recent_turns=2)
    assert "indigo-raven-418" not in context["brief"]
    message = get_message(context["older_chunk_ids"][0])
    assert "indigo-raven-418" in message["content"]


def test_search_then_read_sections_scrolls_a_session(mcp_store):
    log = "\n".join(f"User: turn {i} talks about topic{i} in some detail" for i in range(6))
    seed = db.connect()
    save_conversation(seed, log, "Scrolling", "claude")
    seed.close()

    hit = search_memory("topic3")[0]
    assert hit["title"] == "Scrolling" and hit["position"] == 4 and hit["of"] == 6
    page = read_sections(hit["chunk_id"], older=1, newer=1)
    assert [s["position"] for s in page["sections"]] == [3, 4, 5]
    assert read_sections(page["newer_id"], newer=5)["newer_id"] is None


def test_read_sections_unknown_id_raises(mcp_store):
    with pytest.raises(ValueError):
        read_sections(999999)
