"""Keyword recall for natural multi-word queries, and telling "no match" from a match."""

import pytest

from living_library import db
from living_library.ingest import save_conversation
from living_library.search import search


@pytest.fixture
def keyword_only(monkeypatch):
    """mock_embed makes every vector identical, so switch the semantic signal off."""
    monkeypatch.setattr("living_library.search.MAX_DISTANCE", -1.0)


@pytest.fixture
def store(db_conn, mock_embed, keyword_only):
    spread = save_conversation(
        db_conn,
        "User: the quokkaflux service keeps timing out\n"
        "Assistant: that looks like a deadlock in the blocking queue\n"
        "User: it is written in python by the way",
        "Spread",
    )
    together = save_conversation(
        db_conn, "User: quokkaflux blocking python in one line", "Together"
    )
    unrelated = save_conversation(db_conn, "User: python packaging question", "Packaging")
    return {"spread": spread, "together": together, "unrelated": unrelated}


def ids(rows):
    return [row["id"] for row in rows]


def test_terms_spread_over_sections_still_match_and_one_section_ranks_first(db_conn, store):
    found = ids(search(db_conn, "quokkaflux blocking python"))
    assert found[0] == store["together"]
    assert store["spread"] in found
    assert store["unrelated"] not in found


def test_stopwords_do_not_count_toward_the_and(db_conn, store):
    found = ids(search(db_conn, "how do I fix the quokkaflux deadlock"))
    assert found == [] or store["spread"] in found
    assert ids(search(db_conn, "the quokkaflux deadlock")) == [store["spread"]]
    assert db.fts_terms("how do I fix the quokkaflux") == ["fix", "quokkaflux"]
    assert db.fts_terms("how do I") == ["how", "do", "I"]


def test_terms_not_in_the_store_return_nothing(db_conn, store):
    assert search(db_conn, "zebra lasagna") == []
    assert search(db_conn, "quokkaflux lasagna") == []


def test_results_carry_score_and_how_they_matched(db_conn, store):
    top = search(db_conn, "quokkaflux")[0]
    assert top["matched"] == ["keyword"]
    assert top["weak"] is False
    assert top["score"] > 0


def test_strong_only_false_keeps_weak_results_flagged(db_conn, store):
    rows = search(db_conn, "python lasagna", strong_only=False)
    assert rows and all(row["weak"] for row in rows)
    assert search(db_conn, "python lasagna") == []
