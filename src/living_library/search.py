"""Search: the two-tier retrieval that makes the store useful.

Tier 1 (cheap): rank over summaries/titles/tags. Return a short list.
Tier 2 (expensive): load the full transcript only for a chosen match.

Hybrid search = keyword (FTS, precise) + semantic (vectors, catches rephrasing).
"""

import re
import sqlite3
from datetime import datetime, timedelta, timezone

from living_library import db
from living_library.embeddings import MODEL_NAME, embed

CANDIDATE_POOL = 20


def assert_active_embedder(conn: sqlite3.Connection) -> None:
    """Refuse to search if the active model isn't the one that built the store."""
    stored = db.get_meta(conn, "embedding_model")
    if stored is not None and stored != MODEL_NAME:
        raise RuntimeError(
            f"This store's vectors were built with '{stored}', but the active "
            f"embedding model is '{MODEL_NAME}'. Searching would compare "
            f"incomparable vectors. Run `reembed` to move the store, or restore the original model."
        )


CHUNK_POOL = 100
SNIPPET_CHARS = 200


def _best_per_conversation(rows) -> tuple[list[int], dict[int, sqlite3.Row]]:
    """Collapse ranked section hits to ranked conversations; the best section wins."""
    order, best = [], {}
    for row in rows:
        conv_id = row["conversation_id"]
        if conv_id not in best:
            best[conv_id] = row
            order.append(conv_id)
    return order, best


def _excerpt(text: str, limit: int = SNIPPET_CHARS) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text.rfind(" ", 0, limit)
    return text[: cut if cut > limit // 2 else limit] + "..."


# With a filter, most candidates may be filtered out, so each list fetches more.
FILTERED_POOL_FACTOR = 5


def parse_since(value: str | None) -> str | None:
    """Turn "7d", "2w", "12h" or "2026-11-01" into a created_at bound (UTC text).

    Returns None for None or an empty string. created_at is stored as
    ``YYYY-MM-DD HH:MM:SS`` in UTC, so the bound compares as text.
    """
    if not value or not value.strip():
        return None
    value = value.strip().lower()
    match = re.fullmatch(r"(\d+)\s*([hdw])", value)
    if match:
        amount, unit = int(match.group(1)), match.group(2)
        delta = {
            "h": timedelta(hours=amount),
            "d": timedelta(days=amount),
            "w": timedelta(weeks=amount),
        }[unit]
        return (datetime.now(timezone.utc) - delta).strftime("%Y-%m-%d %H:%M:%S")
    try:
        return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        raise ValueError(
            f"Cannot read since={value!r}; use a number of hours/days/weeks (12h, 7d, 2w) "
            "or a date (2026-11-01)"
        ) from None


def search(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 5,
    sources: list[str] | None = None,
    exclude_sources: list[str] | None = None,
    since: str | None = None,
) -> list[dict]:
    """Hybrid search over conversations and their sections, returning lightweight results.

    Uses four rankings: keyword (FTS5) and semantic (vector) search over
    conversation titles and summaries, and the same two over sections (windows of
    the transcript). Reciprocal Rank Fusion merges the two keyword lists and the
    two semantic lists, then keyword against semantic. Section hits are collapsed to their
    conversation, best rank first, so a topic that only comes up deep inside a long
    session is still found. Never returns full_log.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    query : str
        The search query.
    limit : int, optional
        Maximum number of results to return (default 5).
    sources, exclude_sources : list[str] or None, optional
        Keep only, or drop, conversations whose source starts with any of these
        (``"claude-code"``, ``"fleet:"`` for every fleet run).
    since : str or None, optional
        Only conversations first saved after this: ``"7d"``, ``"2w"``, ``"12h"``
        or a date such as ``"2026-11-01"``.

    Returns
    -------
    list[dict]
        Rows with ``id``, ``title`` and ``summary``, most relevant first. When a
        section matched, the row also has ``chunk_id`` (pass it to read_sections),
        ``snippet`` (about 200 characters; keyword matches are wrapped in ``[ ]``),
        and ``position`` / ``of`` (where that section sits in the conversation).
    """
    assert_active_embedder(conn)
    allowed = db.filter_conversation_ids(conn, sources, exclude_sources, parse_since(since))
    factor = 1 if allowed is None else FILTERED_POOL_FACTOR
    pool, chunk_pool = CANDIDATE_POOL * factor, CHUNK_POOL * factor

    def keep(rows, key):
        return rows if allowed is None else [row for row in rows if row[key] in allowed]

    query_vector = embed(query)
    fts_ids = [row["id"] for row in keep(db.search_fts(conn, query, pool), "id")]
    vec_ids = [
        row["conversation_id"]
        for row in keep(db.search_vectors(conn, query_vector, pool), "conversation_id")
    ]
    chunk_fts_ids, chunk_fts_best = _best_per_conversation(
        keep(db.search_chunks_fts(conn, query, chunk_pool), "conversation_id")
    )
    chunk_vec_ids, chunk_vec_best = _best_per_conversation(
        keep(db.search_chunk_vectors(conn, query_vector, chunk_pool), "conversation_id")
    )
    # Fuse in two stages: keyword lists together and semantic lists together, then
    # the two against each other. A flat four-way fusion let conversations that are
    # merely near in both vector lists outrank an exact rare-keyword hit, which
    # only ever shows up in the keyword lists.
    keyword_ids = fuse([fts_ids, chunk_fts_ids])
    semantic_ids = fuse([vec_ids, chunk_vec_ids])
    ranked_ids = fuse([keyword_ids, semantic_ids])[:limit]

    results = []
    for conv_id in ranked_ids:
        row = db.get_summary_row(conn, conv_id)
        if row is None:
            continue
        result = dict(row)
        hit = _pick_section(conv_id, chunk_fts_ids, chunk_fts_best, chunk_vec_ids, chunk_vec_best)
        if hit is not None:
            chunk_id, snippet = hit
            position = db.section_position(conn, chunk_id)
            if snippet is None:
                section = db.get_message_chunk(conn, chunk_id)
                snippet = _excerpt(section["content"]) if section else ""
            result.update(
                chunk_id=chunk_id,
                snippet=snippet,
                position=position[0] if position else None,
                of=position[1] if position else None,
            )
        results.append(result)
    return results


def _pick_section(conv_id, fts_ids, fts_best, vec_ids, vec_best):
    """Choose the section to point at: the one ranked higher in its own list.

    Ties go to the keyword hit, whose snippet shows the matched words.
    """
    fts_rank = fts_ids.index(conv_id) if conv_id in fts_best else None
    vec_rank = vec_ids.index(conv_id) if conv_id in vec_best else None
    if fts_rank is not None and (vec_rank is None or fts_rank <= vec_rank):
        row = fts_best[conv_id]
        return row["chunk_id"], _excerpt(row["snippet"], SNIPPET_CHARS + 40)
    if vec_rank is not None:
        return vec_best[conv_id]["chunk_id"], None
    return None


def fuse(ranked_lists: list[list[int]], k: int = 60) -> list[int]:
    """Merge ranked id lists into one ranking via Reciprocal Rank Fusion.

    Each id scores the sum of 1 / (k + rank) across the lists it appears in, so
    ids found by multiple search methods rank higher and duplicates are merged.

    Parameters
    ----------
    ranked_lists : list[list[int]]
        Each inner list is conversation ids in rank order (best first).
    k : int, optional
        RRF damping constant; larger values flatten the weight of top ranks
        (default 60).

    Returns
    -------
    list[int]
        Conversation ids ordered by fused score, best first.
    """
    scores = {}
    for ranked_list in ranked_lists:
        for rank, id in enumerate(ranked_list):
            score = 1 / (k + rank)
            scores[id] = scores.get(id, 0) + score
    return sorted(scores, key=scores.get, reverse=True)
