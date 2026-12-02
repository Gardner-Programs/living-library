"""Rebuild per-section rows (message_chunks) and structured turns from full_log.

Conversations saved before section summaries existed have no sections, and ones
saved before windowing have sections far longer than the embedding model reads.
Rechunking regenerates both from the canonical transcript. Same pattern as
resummarize: back up first, do the slow work outside any transaction, then write
under the write lock, redoing any conversation whose transcript changed mid-run.
"""

import sqlite3

from living_library import db
from living_library.chunking import WINDOW_THRESHOLD, build_chunks
from living_library.embeddings import embed
from living_library.messages import parse_messages


def _select(conn: sqlite3.Connection, missing_only: bool) -> list[sqlite3.Row]:
    """Rows to rebuild; "missing" also covers sections that have no vector yet."""
    if not missing_only:
        return db.list_for_rechunk(conn, missing_only=False)
    selected = {
        row["id"]: row
        for row in db.list_for_rechunk(conn, missing_only=True, max_chars=WINDOW_THRESHOLD)
    }
    unembedded = db.conversations_missing_section_vectors(conn) - set(selected)
    if unembedded:
        for row in db.list_for_rechunk(conn, missing_only=False):
            if row["id"] in unembedded:
                selected[row["id"]] = row
    return [selected[conv_id] for conv_id in sorted(selected)]


def plan_rechunk(conn: sqlite3.Connection, missing_only: bool = True) -> dict:
    """Describe the conversations selected for rechunking."""
    return {"count": len(_select(conn, missing_only)), "missing_only": missing_only}


def _derive(full_log: str, summarize) -> tuple[list[dict], list[dict]]:
    chunks = build_chunks(full_log, summarize)
    for chunk in chunks:
        chunk["embedding"] = embed(chunk["content"])
    return parse_messages(full_log), chunks


def rechunk_store(
    conn: sqlite3.Connection, missing_only: bool = True, summarize=None, progress=None
) -> dict:
    """Back up, then rebuild sections, their vectors and turns for the selected conversations.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection with no transaction in progress.
    missing_only : bool, optional
        Only conversations with no sections, unwindowed (oversized) sections, or
        sections without vectors (default True); False rebuilds every conversation.
    summarize : callable or None, optional
        Section summarizer; defaults to the configured one.
    progress : callable or None, optional
        Called as ``progress(done, total)`` after each conversation is computed.

    Returns
    -------
    dict
        ``count`` (conversations rebuilt), ``sections`` (rows written) and
        ``backup`` (path of the pre-run snapshot).
    """
    backup_path = db.backup(conn, "pre-rechunk")
    rows = _select(conn, missing_only)
    logs = {row["id"]: row["full_log"] for row in rows}
    derived = {}
    for done, (conv_id, full_log) in enumerate(logs.items(), start=1):
        derived[conv_id] = _derive(full_log, summarize)
        if progress:
            progress(done, len(logs))

    conn.execute("BEGIN IMMEDIATE")
    try:
        sections = 0
        for conv_id in list(derived):
            row = conn.execute(
                "SELECT full_log FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            if row is None:
                derived.pop(conv_id)
                continue
            if row["full_log"] != logs[conv_id]:
                derived[conv_id] = _derive(row["full_log"], summarize)
            messages, chunks = derived[conv_id]
            db.write_messages(conn, conv_id, messages)
            db.write_message_chunks(conn, conv_id, chunks)
            sections += len(chunks)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return {"count": len(derived), "sections": sections, "backup": backup_path}
