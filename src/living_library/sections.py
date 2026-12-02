"""Read a conversation a few sections at a time, starting from a search hit.

Search returns a ``chunk_id``. ``read_sections`` returns that section plus up to
``older`` / ``newer`` neighbours, oldest to newest, and cursors (``older_id``,
``newer_id``) for the next sections in each direction. A caller scrolls with
``read_sections(older_id, older=2)`` and never has to load the whole transcript.
"""

import sqlite3

from living_library import db

DEFAULT_MAX_CHARS = 4000


def read_sections(
    conn: sqlite3.Connection,
    chunk_id: int,
    older: int = 0,
    newer: int = 0,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> dict | None:
    """Return a section and its neighbours, capped at about ``max_chars`` of text.

    The cap trims the farthest neighbours first and never the requested section,
    which is always returned whole. When anything requested was trimmed,
    ``truncated`` is true and the cursors point at the first section not returned,
    so paging continues with no gaps and no repeats.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    chunk_id : int
        The section to centre on (from a search result or a cursor).
    older, newer : int, optional
        How many neighbouring sections to include before and after it.
    max_chars : int, optional
        Soft limit on the total ``content`` length returned.

    Returns
    -------
    dict or None
        ``conversation_id``, ``title``, ``sections`` (each with ``id``,
        ``position``, ``turn_index``, ``part``, ``role``, ``model``, ``content``),
        ``of`` (total sections), ``older_id``, ``newer_id`` and ``truncated``;
        None if no section has that id.
    """
    if older < 0 or newer < 0:
        raise ValueError("older and newer must be zero or more")
    hit = db.get_message_chunk(conn, chunk_id)
    if hit is None:
        return None
    sections = db.list_sections(conn, hit["conversation_id"])
    index = next(i for i, row in enumerate(sections) if row["id"] == chunk_id)
    start = max(0, index - older)
    end = min(len(sections), index + newer + 1)
    requested = (index - start) + (end - index - 1)

    # Drop the farthest neighbour, alternating sides, until the text fits.
    def size(lo, hi):
        return sum(len(row["content"]) for row in sections[lo:hi])

    while size(start, end) > max_chars and (start < index or end > index + 1):
        if (index - start) >= (end - index - 1) and start < index:
            start += 1
        else:
            end -= 1
    truncated = (index - start) + (end - index - 1) < requested

    conversation = db.get_summary_row(conn, hit["conversation_id"])
    return {
        "conversation_id": hit["conversation_id"],
        "title": conversation["title"] if conversation else None,
        "of": len(sections),
        "sections": [
            {
                "id": row["id"],
                "position": position + 1,
                "turn_index": row["turn_index"],
                "part": row["part"],
                "role": row["role"],
                "model": row["model"],
                "content": row["content"],
            }
            for position, row in enumerate(sections[start:end], start=start)
        ],
        "older_id": sections[start - 1]["id"] if start > 0 else None,
        "newer_id": sections[end]["id"] if end < len(sections) else None,
        "truncated": truncated,
    }
