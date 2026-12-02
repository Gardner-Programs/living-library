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
from living_library.settings import env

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


# Vector distance (L2 on unit vectors) at or under which a hit counts as a real
# match: 1.0 is cosine similarity 0.5. On the owner's store, true matches for
# reworded queries sat at 0.70-0.94 and unrelated queries' best hits at 1.10+.
MAX_DISTANCE = float(env("MAX_DISTANCE", "1.0"))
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
    strong_only: bool = True,
    semantic: bool = True,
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
    strong_only : bool, optional
        Drop results with no real match (default True), so an empty list means
        nothing matched. False keeps them, flagged ``weak: true``.
    semantic : bool, optional
        Also rank by meaning (default True). False is keyword-only: exact-term
        lookups that never load the embedding model (or torch).

    Returns
    -------
    list[dict]
        Rows with ``id``, ``title``, ``summary``, ``score`` (fused rank score),
        ``matched`` (``keyword`` and/or ``semantic``) and ``weak``, most relevant
        first; empty when nothing matched (with ``strong_only``). When a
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

    query_vector = embed(query) if semantic else None

    def keyword_rows(search_fn, size, key):
        """AND first; if that finds too little, top up with OR (bm25 ranks more terms first).

        Returns (all rows, the AND rows alone)."""
        exact = keep(search_fn(conn, query, size), key)
        rows = list(exact)
        if len(rows) < size and len(db.fts_terms(query)) > 1:
            have = {row[key] for row in rows}
            rows += [r for r in keep(search_fn(conn, query, size, "OR"), key) if r[key] not in have]
        return rows, exact

    fts_rows, fts_exact = keyword_rows(db.search_fts, pool, "id")
    fts_ids = [row["id"] for row in fts_rows]
    vec_rows = (
        keep(db.search_vectors(conn, query_vector, pool), "conversation_id") if semantic else []
    )
    vec_ids = [row["conversation_id"] for row in vec_rows]
    chunk_fts_rows, chunk_fts_exact = keyword_rows(db.search_chunks_fts, chunk_pool, "chunk_id")
    # Conversations containing every term, just not in one section, rank right after
    # exact section hits, by their best section for the rarest term. Otherwise an
    # everyday word in the query ("python") would flood the OR top-up and push them out.
    all_terms = _conversations_with_every_term(conn, query, allowed)
    if all_terms:
        rarest = min(db.fts_terms(query), key=lambda t: len(db.conversations_with_term(conn, t)))
        have = {row["chunk_id"] for row in chunk_fts_exact}
        spread = [
            row
            for row in db.search_chunks_fts(conn, rarest, chunk_pool * 10)
            if row["conversation_id"] in all_terms and row["chunk_id"] not in have
        ]
        rest = [
            r
            for r in chunk_fts_rows[len(chunk_fts_exact) :]
            if r["chunk_id"] not in {x["chunk_id"] for x in spread}
        ]
        chunk_fts_rows = chunk_fts_exact + spread + rest
    chunk_fts_ids, chunk_fts_best = _best_per_conversation(chunk_fts_rows)
    chunk_vec_rows = (
        keep(db.search_chunk_vectors(conn, query_vector, chunk_pool), "conversation_id")
        if semantic
        else []
    )
    chunk_vec_ids, chunk_vec_best = _best_per_conversation(chunk_vec_rows)

    # Fuse in two stages: keyword lists together and semantic lists together, then
    # the two against each other. A flat four-way fusion let conversations that are
    # merely near in both vector lists outrank an exact rare-keyword hit, which
    # only ever shows up in the keyword lists.
    keyword_ids = fuse([fts_ids, chunk_fts_ids])
    semantic_ids = fuse([vec_ids, chunk_vec_ids])
    scores = fuse_scores([keyword_ids, semantic_ids])
    strong = _strong_matches(fts_exact, chunk_fts_exact, all_terms, vec_rows, chunk_vec_rows)
    ranked_ids = [
        conv_id
        for conv_id in sorted(scores, key=scores.get, reverse=True)
        if conv_id in strong or not strong_only
    ][:limit]

    results = []
    for conv_id in ranked_ids:
        row = db.get_summary_row(conn, conv_id)
        if row is None:
            continue
        result = dict(row)
        matched = sorted(strong.get(conv_id, ()))
        result.update(score=round(scores[conv_id], 5), matched=matched, weak=not matched)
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


def _conversations_with_every_term(conn, query, allowed) -> set[int]:
    """Conversations that contain every query term somewhere (multi-term queries only)."""
    terms = db.fts_terms(query)
    if len(terms) < 2:
        return set()
    found = None
    for term in terms:
        ids = db.conversations_with_term(conn, term)
        found = ids if found is None else found & ids
        if not found:
            return set()
    return found if allowed is None else found & allowed


def _strong_matches(fts_exact, chunk_fts_exact, all_terms, vec_rows, chunk_vec_rows):
    """Map each conversation with real evidence to how it matched.

    ``keyword``: every query term appears in it (in one section, in its title or
    summary, or spread across sections). ``semantic``: a summary or section within
    MAX_DISTANCE of the query. Conversations that only share an everyday word, or
    are merely the least distant of unrelated vectors, are left out, so a query
    about something never discussed returns nothing.
    """
    strong: dict[int, set[str]] = {}
    keyword = {r["id"] for r in fts_exact} | {r["conversation_id"] for r in chunk_fts_exact}
    for conv_id in keyword | all_terms:
        strong.setdefault(conv_id, set()).add("keyword")
    for row in [*vec_rows, *chunk_vec_rows]:
        if row["distance"] <= MAX_DISTANCE:
            strong.setdefault(row["conversation_id"], set()).add("semantic")
    return strong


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


def fuse_scores(ranked_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion scores: each id gets the sum of 1 / (k + rank) over lists."""
    scores: dict[int, float] = {}
    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list):
            scores[item] = scores.get(item, 0) + 1 / (k + rank)
    return scores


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
