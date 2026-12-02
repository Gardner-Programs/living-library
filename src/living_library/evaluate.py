"""Search evaluation: how often does search put the right conversation in the top k?

A query file is a JSON list of ``{"query": "...", "expected": [conversation ids]}``
(``expected`` may also be a single id, and ``note`` is free text). An empty
``expected`` list means the query is about something not in the store, and it
passes only when search returns nothing. A query counts as
found when any expected id is in the top ``k`` results. Real queries name private
conversations, so keep them in a gitignored file (``eval/*.local.json``); the
repo ships a synthetic set in tests/eval for CI.
"""

import json
import sqlite3
from pathlib import Path

from living_library.search import search


def load_queries(path: str | Path) -> list[dict]:
    """Read and normalize a query file; ``expected`` always becomes a list of ints."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("A query file must be a JSON list")
    queries = []
    for item in data:
        expected = item["expected"]
        expected = [int(x) for x in expected] if isinstance(expected, list) else [int(expected)]
        queries.append({**item, "expected": expected})
    return queries


def evaluate(conn: sqlite3.Connection, queries: list[dict], k: int = 5, search_fn=search) -> dict:
    """Run each query and report recall@k, mean reciprocal rank and per-query ranks.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    queries : list[dict]
        Normalized queries from load_queries.
    k : int, optional
        Cut-off for recall (default 5).
    search_fn : callable, optional
        ``search_fn(conn, query, limit)``; swap in another ranking to compare.

    Returns
    -------
    dict
        ``recall`` (fraction found in the top k), ``mrr`` (mean of 1/rank, 0 when
        not found), ``k``, ``total``, and ``results`` with each query's ``rank``
        (1-based, or None).
    """
    results = []
    for item in queries:
        ids = [row["id"] for row in search_fn(conn, item["query"], k)]
        if not item["expected"]:
            # An empty expected list means "this is not in the store": pass on no results.
            rank = None if ids else 1
        else:
            rank = next(
                (i + 1 for i, conv_id in enumerate(ids) if conv_id in item["expected"]), None
            )
        results.append({**item, "rank": rank, "top": ids})
    found = [r for r in results if r["rank"] is not None]
    total = len(results)
    return {
        "k": k,
        "total": total,
        "recall": len(found) / total if total else 0.0,
        "mrr": sum(1 / r["rank"] for r in found) / total if total else 0.0,
        "results": results,
    }
