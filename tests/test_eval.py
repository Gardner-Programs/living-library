"""Search eval on a synthetic store: recall@k for mid-session keywords and rephrasings.

Uses the real embedding model, like test_smoke, so semantic matches are meaningful.
The private real-store query set lives in a gitignored eval/*.local.json.
"""

import json
import sys
from pathlib import Path

import pytest

import living_library.cli as cli
from living_library import db
from living_library.evaluate import evaluate, load_queries
from living_library.ingest import save_conversation
from living_library.search import fuse

EVAL_DIR = Path(__file__).parent / "eval"


@pytest.fixture(autouse=True)
def synthetic_distance(monkeypatch):
    """The synthetic corpus is a few short, repetitive sentences, so even true matches
    sit at L2 distance 1.08-1.21 (nonsense 1.32+). The default cutoff (1.0) is tuned
    on a real store; widen it for this corpus only."""
    monkeypatch.setattr("living_library.search.MAX_DISTANCE", 1.25)


@pytest.fixture(scope="module")
def eval_store(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("eval") / "eval.db")
    db.init_db(path)
    conn = db.connect(path)
    for item in json.loads((EVAL_DIR / "conversations.json").read_text(encoding="utf-8")):
        save_conversation(conn, item["full_log"], title=item["title"])
    yield conn
    conn.close()


def conversation_level_only(conn, query, limit):
    """The pre-section ranking: titles and summaries only."""
    from living_library.embeddings import embed

    fts = [r["id"] for r in db.search_fts(conn, query, 20)]
    vec = [r["conversation_id"] for r in db.search_vectors(conn, embed(query), 20)]
    return [{"id": i} for i in fuse([fts, vec])[:limit]]


def test_load_queries_normalizes_expected(tmp_path):
    path = tmp_path / "q.json"
    path.write_text('[{"query": "a", "expected": 3}, {"query": "b", "expected": ["4", 5]}]')
    assert [q["expected"] for q in load_queries(path)] == [[3], [4, 5]]


def test_load_queries_rejects_non_list(tmp_path):
    path = tmp_path / "q.json"
    path.write_text("{}")
    with pytest.raises(ValueError):
        load_queries(path)


def test_section_search_finds_every_synthetic_query(eval_store):
    report = evaluate(eval_store, load_queries(EVAL_DIR / "queries.json"), k=5)
    misses = [r["query"] for r in report["results"] if r["rank"] is None]
    assert misses == []
    assert report["recall"] == 1.0


def test_conversation_level_search_misses_mid_session_keywords(eval_store):
    keywords = [
        q for q in load_queries(EVAL_DIR / "queries.json") if "mid-session" in q.get("note", "")
    ]
    before = evaluate(eval_store, keywords, k=5, search_fn=conversation_level_only)
    after = evaluate(eval_store, keywords, k=5)
    assert after["recall"] == 1.0
    assert after["mrr"] > before["mrr"]


def test_cli_eval_reports_recall(eval_store, monkeypatch, capsys):
    monkeypatch.setattr(db, "connect", lambda *a, **k: eval_store)
    monkeypatch.setattr(
        sys, "argv", ["living_library", "eval", str(EVAL_DIR / "queries.json"), "--verbose"]
    )
    cli.main()
    out = capsys.readouterr().out
    assert "recall@5: 1.00 (14/14)" in out
    assert "rank 1" in out
