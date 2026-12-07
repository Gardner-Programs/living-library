"""Database access layer.

Keep ALL SQLite-specific code in this one module. If you ever migrate to
Postgres, this is the only file that should need to change.
"""

import sqlite3
from datetime import datetime
from pathlib import Path

import sqlite_vec

from living_library.settings import env, resolve_db_path

DB_PATH = resolve_db_path(env("DB_PATH", "data/akashic.db"))
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schema.sql"
BUSY_TIMEOUT_S = float(env("BUSY_TIMEOUT_S", "30"))


def connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection configured for Living Library.

    Applies per-connection setup that does not persist in the database file:
    enables foreign-key enforcement, sets row_factory so rows are accessible by
    column name, and loads the sqlite-vec extension so vector queries work. The
    parent directory is created if missing. The caller owns the returned
    connection and is responsible for closing it.

    Parameters
    ----------
    db_path : str, optional
        Path to the SQLite database file, created if it does not exist
        (default LIVING_LIBRARY_DB_PATH).

    Returns
    -------
    sqlite3.Connection
        An open connection with foreign keys on, the Row factory set, and
        sqlite-vec loaded.
    """
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    # Wait for another writer (the auto-save hook, a backfill, the fleet) instead
    # of failing at once with "database is locked".
    conn = sqlite3.connect(db_path, timeout=BUSY_TIMEOUT_S)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    """Create the schema if it does not already exist.

    Reads schema.sql and runs it against a fresh connection. Safe to call
    repeatedly: every statement uses CREATE ... IF NOT EXISTS. Opens and closes
    its own connection.

    Parameters
    ----------
    db_path : str, optional
        Path to the SQLite database file (default LIVING_LIBRARY_DB_PATH).
    """
    from living_library.migrations import LATEST_VERSION, MIGRATIONS

    schema = SCHEMA_PATH.read_text()
    conn = connect(db_path)
    try:
        version = _schema_version(conn)
        if version is not None and version > LATEST_VERSION:
            raise RuntimeError(
                f"This store is at schema version {version}, newer than this release "
                f"supports ({LATEST_VERSION}). Upgrade Living Library."
            )
        # Each migration commits with its version bump, so a failure leaves the
        # store at the last good version. The version is re-read under the write
        # lock because the auto-save hook and the MCP server may both get here.
        for number, migrate in MIGRATIONS:
            if version is None or number <= version:
                continue
            # Explicit BEGIN: Python's sqlite3 does not open a transaction for DDL.
            conn.execute("BEGIN IMMEDIATE")
            try:
                if _schema_version(conn) < number:
                    migrate(conn)
                    _ensure_meta_table(conn)
                    conn.execute(
                        """INSERT INTO store_meta (key, value) VALUES ('schema_version', ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
                        (str(number),),
                    )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        with conn:
            conn.executescript(schema)
        set_meta(conn, "schema_version", str(LATEST_VERSION))
    finally:
        conn.close()


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Migrate the store behind ``conn`` if it is older than this release.

    Writers that only call connect() (the fleet saves through save_session
    directly) would otherwise write new columns into an old table. A store
    that is current costs one indexed read.
    """
    from living_library.migrations import LATEST_VERSION

    if _has_meta_table(conn) and get_meta(conn, "schema_version") == str(LATEST_VERSION):
        return
    db_file = conn.execute("PRAGMA database_list").fetchone()["file"]
    if db_file:
        init_db(db_file)


def _schema_version(conn: sqlite3.Connection) -> int | None:
    """The recorded schema version, else one inferred from the tables (None if empty)."""
    from living_library.migrations import infer_version

    stored = get_meta(conn, "schema_version") if _has_meta_table(conn) else None
    if stored is None:
        return infer_version(conn)
    try:
        return int(stored)
    except ValueError:
        raise RuntimeError(f"Invalid schema_version {stored!r} in store_meta") from None


def _has_meta_table(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'store_meta'").fetchone()
        is not None
    )


def _ensure_meta_table(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)")


def insert_conversation(
    conn: sqlite3.Connection, title: str, full_log: str, summarizer=None, summary=None, source=None
) -> int:
    """Insert a conversation and return its new auto-generated id.

    The keyword-search index (conversations_fts) is kept in sync automatically
    by an AFTER INSERT trigger; the semantic vector is stored separately via
    insert_vector.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    title : str
        Human-readable title (indexed for keyword search).
    full_log : str
        The complete transcript text.
    summarizer : str or None, optional
        Identifier of the summarizer backend that produced the summary,
        recorded as per-conversation provenance.
    summary : str or None, optional
        Short summary (indexed for keyword search; pass it here so the FTS
        trigger picks it up at insert time).
    source : str or None, optional
        Which model or app the conversation came from.

    Returns
    -------
    int
        The auto-generated id of the new conversations row.
    """
    with conn:
        cur = conn.execute(
            """INSERT INTO conversations (title, full_log, summarizer, summary, source)
            VALUES (?, ?, ?, ?, ?)""",
            (title, full_log, summarizer, summary, source),
        )
    return cur.lastrowid


def upsert_conversation(
    conn: sqlite3.Connection,
    session_id: str,
    title: str,
    full_log: str,
    summarizer=None,
    summary=None,
    source=None,
    thread_id=None,
) -> int:
    """Insert a conversation, or update the existing row for this session_id.

    The auto-save path calls this once per turn with the same session_id as a
    live session grows, so it updates the existing row and inserts only for a
    new session. This avoids advancing the conversations AUTOINCREMENT
    sequence on every turn. Returns the conversation id either way. Manual
    saves that have no session go through insert_conversation instead; this
    function is the session-keyed path.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    session_id : str
        Stable per-session id used as the conflict target; one client session
        maps to exactly one conversations row.
    title : str
        Human-readable title.
    full_log : str
        The complete transcript text as it stands this turn (overwrites the
        prior value on update).
    summarizer : str or None, optional
        Identifier of the summarizer backend that produced the summary.
    summary : str or None, optional
        Short summary (indexed for keyword search).
    source : str or None, optional
        Which model or app the conversation came from.
    thread_id : str or None, optional
        Logical conversation this session belongs to; None means the session is
        its own thread.

    Returns
    -------
    int
        The id of the inserted or updated conversations row.
    """
    with conn:
        row = conn.execute(
            """UPDATE conversations
            SET title = ?, full_log = ?, summarizer = ?, summary = ?, source = ?, thread_id = ?
            WHERE session_id = ?
            RETURNING id""",
            (title, full_log, summarizer, summary, source, thread_id, session_id),
        ).fetchone()
        if row is None:
            row = conn.execute(
                """INSERT INTO conversations
                (session_id, title, full_log, summarizer, summary, source, thread_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                RETURNING id""",
                (session_id, title, full_log, summarizer, summary, source, thread_id),
            ).fetchone()
    return row["id"]


def write_messages(conn: sqlite3.Connection, conversation_id: int, messages: list[dict]) -> None:
    """Replace a conversation's structured turns without committing."""
    conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
    conn.executemany(
        """INSERT INTO messages (conversation_id, turn_index, role, content, model)
        VALUES (?, ?, ?, ?, ?)""",
        [
            (conversation_id, index, row["role"], row["content"], row["model"])
            for index, row in enumerate(messages)
        ],
    )


def replace_messages(conn: sqlite3.Connection, conversation_id: int, messages: list[dict]) -> None:
    """Replace the structured turns derived from a conversation's full_log."""
    with conn:
        write_messages(conn, conversation_id, messages)


def get_messages(conn: sqlite3.Connection, conversation_id: int) -> list[sqlite3.Row]:
    """Return structured turns in order."""
    return conn.execute(
        """SELECT turn_index, role, content, model FROM messages
           WHERE conversation_id = ? ORDER BY turn_index""",
        (conversation_id,),
    ).fetchall()


def get_messages_with_chunks(conn: sqlite3.Connection, conversation_id: int) -> list[sqlite3.Row]:
    """Return structured turns in order, each with its first section's id and summary.

    A long turn is stored as several sections (parts); the turn points at part 0,
    and the rest are reached by scrolling from it.
    """
    return conn.execute(
        """SELECT messages.turn_index, messages.role, messages.content, messages.model,
                  message_chunks.id AS chunk_id, message_chunks.summary AS chunk_summary
           FROM messages
           LEFT JOIN message_chunks
             ON message_chunks.conversation_id = messages.conversation_id
            AND message_chunks.turn_index = messages.turn_index
            AND message_chunks.part = 0
           WHERE messages.conversation_id = ?
           ORDER BY messages.turn_index""",
        (conversation_id,),
    ).fetchall()


def write_message_chunks(conn: sqlite3.Connection, conversation_id: int, chunks: list[dict]) -> None:
    """Replace a conversation's sections without committing (caller owns the transaction).

    Each chunk dict has ``turn_index``, ``summary`` and ``content``, and
    optionally ``part`` (default 0), ``role``, ``model`` and ``embedding`` (a
    vector for chunk_vectors, as a list of floats or serialized float32 bytes).
    The old sections' vectors are removed here because vec0 tables have no
    foreign keys to cascade from.
    """
    old_ids = [
        row[0]
        for row in conn.execute("SELECT id FROM message_chunks WHERE conversation_id = ?", (conversation_id,))
    ]
    if old_ids:
        conn.executemany("DELETE FROM chunk_vectors WHERE chunk_id = ?", [(i,) for i in old_ids])
    conn.execute("DELETE FROM message_chunks WHERE conversation_id = ?", (conversation_id,))
    for row in chunks:
        chunk_id = conn.execute(
            """INSERT INTO message_chunks
                (conversation_id, turn_index, part, role, model, summary, content)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            RETURNING id""",
            (
                conversation_id,
                row["turn_index"],
                row.get("part", 0),
                row.get("role"),
                row.get("model"),
                row["summary"],
                row["content"],
            ),
        ).fetchone()[0]
        vector = row.get("embedding")
        if vector is not None:
            if not isinstance(vector, bytes):
                vector = sqlite_vec.serialize_float32(vector)
            conn.execute(
                "INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (?, ?)",
                (chunk_id, vector),
            )


def get_sections_by_content(
    conn: sqlite3.Connection, conversation_id: int
) -> dict[str, tuple[str, bytes | None]]:
    """Map each stored section's text to its (summary, serialized vector or None).

    A live session is re-saved every turn, but most of its sections don't change;
    reusing their summaries and vectors means only new sections cost anything.
    """
    rows = conn.execute(
        """SELECT mc.content, mc.summary, cv.embedding
        FROM message_chunks mc LEFT JOIN chunk_vectors cv ON cv.chunk_id = mc.id
        WHERE mc.conversation_id = ?""",
        (conversation_id,),
    ).fetchall()
    return {row["content"]: (row["summary"], row["embedding"]) for row in rows}


def list_sections(conn: sqlite3.Connection, conversation_id: int) -> list[sqlite3.Row]:
    """Return a conversation's sections in reading order (turn, then window part)."""
    return conn.execute(
        """SELECT id, conversation_id, turn_index, part, role, model, summary, content
        FROM message_chunks WHERE conversation_id = ?
        ORDER BY turn_index, part""",
        (conversation_id,),
    ).fetchall()


def section_position(conn: sqlite3.Connection, chunk_id: int) -> tuple[int, int] | None:
    """Return (1-based position, total sections) of a section in its conversation."""
    row = conn.execute(
        """SELECT
            (SELECT count(*) FROM message_chunks o
             WHERE o.conversation_id = c.conversation_id
               AND (o.turn_index < c.turn_index
                    OR (o.turn_index = c.turn_index AND o.part <= c.part))) AS position,
            (SELECT count(*) FROM message_chunks o
             WHERE o.conversation_id = c.conversation_id) AS total
        FROM message_chunks c WHERE c.id = ?""",
        (chunk_id,),
    ).fetchone()
    return (row["position"], row["total"]) if row else None


def search_chunks_fts(
    conn: sqlite3.Connection, query: str, limit: int = 100, operator: str = "AND"
) -> list[sqlite3.Row]:
    """Keyword search over section summaries and full text, best match first.

    Returns rows of (chunk_id, conversation_id, snippet); the snippet is a short
    excerpt around the matched terms, with matches wrapped in ``[`` and ``]``.
    ``operator`` is ``AND`` (every term in one section) or ``OR`` (any term).
    """
    sanitized = _sanitize_fts_query(query, operator)
    if not sanitized:
        return []
    return conn.execute(
        """SELECT chunks_fts.rowid AS chunk_id, mc.conversation_id,
                  snippet(chunks_fts, 1, '[', ']', '...', 24) AS snippet
        FROM chunks_fts JOIN message_chunks mc ON mc.id = chunks_fts.rowid
        WHERE chunks_fts MATCH ?
        ORDER BY rank
        LIMIT ?""",
        (sanitized, limit),
    ).fetchall()


def search_chunk_vectors(
    conn: sqlite3.Connection, query_vector: list[float], limit: int = 100
) -> list[sqlite3.Row]:
    """Nearest sections to a query vector: rows of (chunk_id, conversation_id, distance)."""
    return conn.execute(
        """SELECT knn.chunk_id, mc.conversation_id, knn.distance
        FROM (SELECT chunk_id, distance FROM chunk_vectors
              WHERE embedding MATCH ? AND k = ?) AS knn
        JOIN message_chunks mc ON mc.id = knn.chunk_id
        ORDER BY knn.distance""",
        (sqlite_vec.serialize_float32(query_vector), limit),
    ).fetchall()


def list_all_section_texts(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Return (id, content) for every section, for a full re-embed."""
    return conn.execute("SELECT id, content FROM message_chunks ORDER BY id").fetchall()


def conversations_missing_section_vectors(conn: sqlite3.Connection) -> set[int]:
    """Ids of conversations with at least one section that has no vector."""
    with_vectors = {row[0] for row in conn.execute("SELECT chunk_id FROM chunk_vectors")}
    return {
        row["conversation_id"]
        for row in conn.execute("SELECT id, conversation_id FROM message_chunks")
        if row["id"] not in with_vectors
    }


def replace_message_chunks(conn: sqlite3.Connection, conversation_id: int, chunks: list[dict]) -> None:
    """Replace a conversation's sections derived from the canonical transcript."""
    with conn:
        write_message_chunks(conn, conversation_id, chunks)


def get_message_chunk(conn: sqlite3.Connection, message_id: int) -> sqlite3.Row | None:
    """Return one full section by its stable database id."""
    return conn.execute(
        """SELECT id, conversation_id, turn_index, part, role, model, summary, content
        FROM message_chunks WHERE id = ?""",
        (message_id,),
    ).fetchone()


def list_for_rechunk(
    conn: sqlite3.Connection, missing_only: bool = True, max_chars: int = 1200
) -> list[sqlite3.Row]:
    """Return (id, full_log) rows whose sections need rebuilding, oldest first.

    With ``missing_only`` this selects conversations that have no sections, or
    any section longer than ``max_chars`` (saved before windowing existed).
    """
    where = ""
    if missing_only:
        where = """WHERE NOT EXISTS (
                SELECT 1 FROM message_chunks mc WHERE mc.conversation_id = conversations.id)
            OR EXISTS (
                SELECT 1 FROM message_chunks mc
                WHERE mc.conversation_id = conversations.id AND length(mc.content) > ?)"""
    params = (max_chars,) if missing_only else ()
    return conn.execute(f"SELECT id, full_log FROM conversations {where} ORDER BY id", params).fetchall()  # noqa: S608 - `where` is a fixed fragment chosen in code; the value is bound as ?


def update_session_log(conn: sqlite3.Connection, session_id: str, full_log: str) -> int | None:
    """Update only an existing session transcript, preserving its summary and vector."""
    with conn:
        row = conn.execute(
            "UPDATE conversations SET full_log = ? WHERE session_id = ? RETURNING id",
            (full_log, session_id),
        ).fetchone()
    return row["id"] if row else None


def find_transcript_overlaps(
    conn: sqlite3.Connection, session_id: str, full_log: str, min_chars: int = 200
) -> list[sqlite3.Row]:
    """Return other conversations whose complete transcript occurs verbatim here."""
    return conn.execute(
        """SELECT id, session_id, thread_id, full_log FROM conversations
        WHERE (session_id IS NULL OR session_id != ?)
          AND length(trim(full_log)) >= ?
          AND instr(?, full_log) > 0
        ORDER BY id""",
        (session_id, min_chars, full_log),
    ).fetchall()


def assign_thread(conn: sqlite3.Connection, conversation_ids: list[int], thread_id: str) -> None:
    """Assign the same logical thread to the given conversation rows."""
    if conversation_ids:
        placeholders = ",".join("?" for _ in conversation_ids)
        with conn:
            conn.execute(
                f"UPDATE conversations SET thread_id = ? WHERE id IN ({placeholders})",  # noqa: S608 - only "?" placeholders are interpolated
                (thread_id, *conversation_ids),
            )


def get_or_create_tag(conn: sqlite3.Connection, name: str) -> int:
    """Return the id of a tag, creating it if it does not exist.

    The name is normalized (stripped and lowercased) so the same tag is not
    duplicated by case or surrounding whitespace, relying on the UNIQUE
    constraint on tags.name.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    name : str
        The tag name.

    Returns
    -------
    int
        The id of the existing or newly created tag.
    """
    tag = name.strip().lower()
    with conn:
        conn.execute("INSERT OR IGNORE INTO tags (name) VALUES (?)", (tag,))
        row = conn.execute("SELECT id FROM tags WHERE name = ?", (tag,)).fetchone()
    return row["id"]


def get_tags(conn: sqlite3.Connection, conv_id: int) -> list[str]:
    """Return the tag names linked to a conversation.

    Joins conversation_tags to tags to resolve the many-to-many link into a flat
    list of tag names.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    conv_id : int
        Id of the conversation whose tags to fetch.

    Returns
    -------
    list[str]
        The tag names linked to the conversation (empty if none).
    """
    rows = conn.execute(
        """SELECT t.name
        FROM tags t
        JOIN conversation_tags ct ON t.id = ct.tag_id
        WHERE ct.conversation_id = ?
        """,
        (conv_id,),
    ).fetchall()
    return [r["name"] for r in rows]


def link_conversation_tag(conn: sqlite3.Connection, conv_id: int, tag_id: int) -> None:
    """Link a conversation to a tag (idempotent).

    Inserts the (conversation_id, tag_id) pair into conversation_tags; a repeated
    link is ignored rather than raising.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    conv_id : int
        Id of the conversation.
    tag_id : int
        Id of the tag.
    """
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO conversation_tags (conversation_id, tag_id) VALUES (?, ?)",
            (conv_id, tag_id),
        )


def get_conversation(conn: sqlite3.Connection, conv_id: int) -> sqlite3.Row | None:
    """Load one full conversation by id (the expensive tier-2 read).

    Call this only on a confirmed match, never for ranking; search returns
    lightweight rows instead.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    conv_id : int
        Primary key of the conversation to load.

    Returns
    -------
    sqlite3.Row or None
        The complete record including full_log, or None if no row matches.
    """
    row = conn.execute(
        """SELECT id, title, summary, source, created_at, full_log
            FROM conversations
            WHERE id = ?""",
        (conv_id,),
    ).fetchone()
    return row


def list_conversations(conn: sqlite3.Connection, limit: int = 20) -> list[sqlite3.Row]:
    """List recent conversations with lightweight fields for browsing."""
    return conn.execute(
        """SELECT id, title, summary, source, created_at
            FROM conversations
            ORDER BY id DESC
            LIMIT ?""",
        (limit,),
    ).fetchall()


def get_summary_row(conn: sqlite3.Connection, conv_id: int) -> sqlite3.Row | None:
    """Load one conversation's lightweight fields by id (id, title, summary).

    Used to build search results from ranked ids without loading the full
    transcript (full_log), which keeps tier-1 search cheap.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    conv_id : int
        Primary key of the conversation to load.

    Returns
    -------
    sqlite3.Row or None
        The lightweight row (id, title, summary), or None if no row matches.
    """
    row = conn.execute(
        """SELECT id, title, summary
            FROM conversations
            WHERE id = ?""",
        (conv_id,),
    ).fetchone()
    return row


def fts_terms(query: str) -> list[str]:
    """Split a query into search terms, dropping common words that carry no topic.

    Stopwords are kept only when the query is nothing but stopwords, so "how do I"
    still searches for something.
    """
    from living_library.stopwords import STOPWORDS

    words = query.split()
    kept = [w for w in words if w.strip(".,;:!?\"'()[]{}").lower() not in STOPWORDS]
    return kept or words


def _sanitize_fts_query(query: str, operator: str = "AND") -> str:
    """Quote each term so FTS5 treats the query as literal text, joined by ``operator``.

    Quoting (doubling any internal quote) neutralizes FTS5 syntax so arbitrary
    input cannot raise an error. ``AND`` requires every term; ``OR`` any of them,
    and FTS5's bm25 rank still puts rows matching more (and rarer) terms first.
    """
    quoted = ['"' + word.replace('"', '""') + '"' for word in fts_terms(query)]
    return f" {operator} ".join(quoted) if operator == "OR" else " ".join(quoted)


def conversations_with_term(conn: sqlite3.Connection, term: str) -> set[int]:
    """Ids of conversations whose title, summary or any section contains ``term``."""
    quoted = '"' + term.replace('"', '""') + '"'
    rows = conn.execute(
        """SELECT mc.conversation_id FROM chunks_fts
        JOIN message_chunks mc ON mc.id = chunks_fts.rowid
        WHERE chunks_fts MATCH ?
        UNION
        SELECT rowid FROM conversations_fts WHERE conversations_fts MATCH ?""",
        (quoted, quoted),
    )
    return {row[0] for row in rows}


def search_fts(
    conn: sqlite3.Connection, query: str, limit: int = 5, operator: str = "AND"
) -> list[sqlite3.Row]:
    """Keyword search over title and summary via FTS5.

    Tier-1 search: returns lightweight rows only, never full_log.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    query : str
        Search terms; stopwords are dropped and the rest joined by ``operator``.
    limit : int, optional
        Maximum number of rows to return (default 5).
    operator : str, optional
        ``AND`` (default; every term must match) or ``OR`` (any term).

    Returns
    -------
    list[sqlite3.Row]
        Rows of (id, title, summary) ranked by relevance, or an empty list when
        nothing matches.
    """
    sanitized = _sanitize_fts_query(query, operator)
    if not sanitized:
        return []
    rows = conn.execute(
        """SELECT rowid AS id, title, summary
            FROM conversations_fts
            WHERE conversations_fts MATCH ?
            ORDER BY rank
            LIMIT ?""",
        (sanitized, limit),
    ).fetchall()
    return rows


def filter_conversation_ids(
    conn: sqlite3.Connection,
    sources: list[str] | None = None,
    exclude_sources: list[str] | None = None,
    since: str | None = None,
) -> set[int] | None:
    """Ids of conversations passing source-prefix and date filters; None when unfiltered.

    ``sources`` / ``exclude_sources`` match by prefix (``"fleet:"`` covers every
    fleet run). ``since`` is a ``YYYY-MM-DD HH:MM:SS`` bound on created_at.
    """
    sources = [s for s in (sources or []) if s]
    exclude_sources = [s for s in (exclude_sources or []) if s]
    if not sources and not exclude_sources and not since:
        return None
    where, params = [], []
    if sources:
        where.append("(" + " OR ".join("coalesce(source, '') LIKE ? ESCAPE '\\'" for _ in sources) + ")")
        params += [_like_prefix(s) for s in sources]
    for prefix in exclude_sources:
        where.append("coalesce(source, '') NOT LIKE ? ESCAPE '\\'")
        params.append(_like_prefix(prefix))
    if since:
        where.append("created_at >= ?")
        params.append(since)
    rows = conn.execute(f"SELECT id FROM conversations WHERE {' AND '.join(where)}", params)  # noqa: S608 - `where` holds fixed fragments with ? placeholders; values go in params
    return {row[0] for row in rows}


def _like_prefix(prefix: str) -> str:
    escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return escaped + "%"


def insert_vector(conn: sqlite3.Connection, conv_id: int, vector: list[float]) -> None:
    """Store a precomputed embedding vector for a conversation.

    The vector must already be produced by embeddings.embed (this layer does not
    embed), and its length must match the summary_vectors dimension. It is
    serialized to float32 bytes for sqlite-vec.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    conv_id : int
        Id of the conversation the vector belongs to.
    vector : list[float]
        The precomputed embedding (length must match the schema dimension).
    """
    with conn:
        conn.execute(
            """INSERT INTO summary_vectors
            (conversation_id, embedding) VALUES (?, ?)""",
            (conv_id, sqlite_vec.serialize_float32(vector)),
        )


def delete_vector(conn: sqlite3.Connection, conv_id: int) -> None:
    """Remove a conversation's stored embedding vector, if it has one.

    Paired with insert_vector to replace a vector on the auto-save update path:
    summary_vectors.conversation_id is a primary key, so a changed summary
    cannot be re-inserted over the old vector directly. Delete the existing row
    first, then insert the fresh embedding. A no-op when no vector is stored.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    conv_id : int
        Id of the conversation whose vector should be removed.
    """
    with conn:
        conn.execute(
            """DELETE FROM summary_vectors
            WHERE conversation_id = ?""",
            (conv_id,),
        )


def write_vector(conn: sqlite3.Connection, conv_id: int, vector: list[float]) -> None:
    """Replace a conversation's vector without committing (caller owns the transaction).

    insert_vector and delete_vector each commit, which inside an explicit
    BEGIN IMMEDIATE would commit the caller's half-finished transaction.
    """
    conn.execute("DELETE FROM summary_vectors WHERE conversation_id = ?", (conv_id,))
    conn.execute(
        "INSERT INTO summary_vectors (conversation_id, embedding) VALUES (?, ?)",
        (conv_id, sqlite_vec.serialize_float32(vector)),
    )


def backup(conn: sqlite3.Connection, label: str = "backup") -> Path:
    """Write a consistent snapshot of the database next to the original file.

    Uses SQLite's online backup API, so the copy is consistent even if another
    process (such as the auto-save hook) writes during it. The file is named
    ``<db file>.<label>-<timestamp>`` in the same directory.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open connection to a file-backed database.
    label : str, optional
        Short tag for the filename, such as "pre-reembed" (default "backup").

    Returns
    -------
    Path
        Path of the backup file.

    Raises
    ------
    RuntimeError
        If the database is in-memory and so has no file to back up next to.
    """
    db_file = conn.execute("PRAGMA database_list").fetchone()["file"]
    if not db_file:
        raise RuntimeError("Cannot back up an in-memory database")
    retention = int(env("BACKUP_RETENTION", "5"))
    if retention < 1:
        raise ValueError("LIVING_LIBRARY_BACKUP_RETENTION must be at least 1")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest = Path(f"{db_file}.{label}-{stamp}")
    target = sqlite3.connect(dest)
    try:
        conn.backup(target)
    finally:
        target.close()
    prune_backups(Path(db_file), label, retention)
    return dest


def prune_backups(db_path: Path, label: str, keep: int) -> int:
    """Keep the newest ``keep`` snapshots for one backup label.

    Returns the number of deleted snapshots.
    """
    if keep < 1:
        raise ValueError("Backup retention must be at least 1")
    snapshots = sorted(db_path.parent.glob(f"{db_path.name}.{label}-*"), key=lambda path: path.name)
    expired = snapshots[:-keep]
    for path in expired:
        path.unlink()
    return len(expired)


def list_for_retitle(conn: sqlite3.Connection, only_untitled: bool = True) -> list[sqlite3.Row]:
    """Return (id, title, summary) rows to retitle, oldest first.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    only_untitled : bool, optional
        Only rows titled "Untitled" or empty (default True); False returns all.

    Returns
    -------
    list[sqlite3.Row]
        Rows of (id, title, summary).
    """
    where = "WHERE title IN ('Untitled', '')" if only_untitled else ""
    return conn.execute(f"SELECT id, title, summary FROM conversations {where} ORDER BY id").fetchall()  # noqa: S608 - `where` is a fixed fragment


def set_title(conn: sqlite3.Connection, conv_id: int, title: str) -> None:
    """Change one conversation's title; the update trigger refreshes FTS.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    conv_id : int
        Id of the conversation.
    title : str
        The new title.
    """
    with conn:
        conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, conv_id))


def list_summaries(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Return every conversation's id and summary, oldest first.

    The input to a full re-embed: summaries are what get embedded. A missing
    summary comes back as None; the caller decides how to embed it.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.

    Returns
    -------
    list[sqlite3.Row]
        Rows of (id, summary) ordered by id.
    """
    return conn.execute("SELECT id, summary FROM conversations ORDER BY id").fetchall()


def list_for_resummarize(conn: sqlite3.Connection, empty_only: bool = True) -> list[sqlite3.Row]:
    """Return (id, full_log, summary) rows to regenerate, oldest first."""
    whitespace = "char(9) || char(10) || char(11) || char(12) || char(13) || ' '"
    where = f"WHERE summary IS NULL OR trim(summary, {whitespace}) = ''" if empty_only else ""
    return conn.execute(f"SELECT id, full_log, summary FROM conversations {where} ORDER BY id").fetchall()  # noqa: S608 - `where` is a fixed fragment


def replace_all_vectors(
    conn: sqlite3.Connection,
    vectors: dict[int, list[float]],
    dim: int,
    meta: dict[str, str] | None = None,
    chunk_vectors: dict[int, list[float]] | None = None,
) -> None:
    """Atomically swap the whole vector table for a freshly built one.

    Drops summary_vectors, recreates it at ``dim``, inserts every vector, and
    writes any ``meta`` keys, all in one transaction. Either the store ends up
    entirely on the new vectors and identity, or nothing changes; two models'
    vectors are never mixed. Recreating the table (rather than updating rows) is
    what lets the dimension change.

    The caller must already hold the write lock (``BEGIN IMMEDIATE``) and owns
    the commit or rollback, so it can do a final consistency check inside the
    same transaction. See reembed.reembed_store.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection inside an open transaction.
    vectors : dict[int, list[float]]
        Conversation id to embedding; every vector must have length ``dim``.
    dim : int
        Dimension for the recreated vector column.
    meta : dict[str, str] or None, optional
        store_meta keys to upsert in the same transaction.

    Raises
    ------
    ValueError
        If any vector's length differs from ``dim``.
    """
    dim = int(dim)
    chunk_vectors = chunk_vectors or {}
    bad = [cid for cid, vec in vectors.items() if len(vec) != dim]
    if bad:
        raise ValueError(f"Vectors for ids {bad[:5]} do not have dimension {dim}")
    bad = [cid for cid, vec in chunk_vectors.items() if len(vec) != dim]
    if bad:
        raise ValueError(f"Section vectors for ids {bad[:5]} do not have dimension {dim}")
    # Section vectors share the store's one embedding model, so they move with it.
    conn.execute("DROP TABLE IF EXISTS chunk_vectors")
    conn.execute(
        f"""CREATE VIRTUAL TABLE chunk_vectors USING vec0(
            chunk_id INTEGER PRIMARY KEY,
            embedding FLOAT[{dim}]
        )"""
    )
    conn.executemany(
        "INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (?, ?)",
        [(cid, sqlite_vec.serialize_float32(vec)) for cid, vec in chunk_vectors.items()],
    )
    conn.execute("DROP TABLE IF EXISTS summary_vectors")
    conn.execute(
        f"""CREATE VIRTUAL TABLE summary_vectors USING vec0(
            conversation_id INTEGER PRIMARY KEY,
            embedding FLOAT[{dim}]
        )"""
    )
    conn.executemany(
        "INSERT INTO summary_vectors (conversation_id, embedding) VALUES (?, ?)",
        [(cid, sqlite_vec.serialize_float32(vec)) for cid, vec in vectors.items()],
    )
    for key, value in (meta or {}).items():
        conn.execute(
            """INSERT INTO store_meta (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
            (key, value),
        )


def search_vectors(conn: sqlite3.Connection, query_vector: list[float], limit: int = 5) -> list[sqlite3.Row]:
    """Semantic nearest-neighbor search over stored summary vectors.

    Takes a precomputed query vector and returns the closest conversations,
    nearest first (smaller distance means more similar). Lightweight rows only;
    load full records separately.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    query_vector : list[float]
        The precomputed embedding of the search query.
    limit : int, optional
        Maximum number of matches to return (default 5).

    Returns
    -------
    list[sqlite3.Row]
        Rows of (conversation_id, distance) ordered nearest first.
    """
    rows = conn.execute(
        """SELECT conversation_id, distance
            FROM summary_vectors
            WHERE embedding MATCH ?
            ORDER BY distance
            LIMIT ?""",
        (sqlite_vec.serialize_float32(query_vector), limit),
    ).fetchall()
    return rows


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    """Write a store-level metadata value, creating or overwriting the key.

    Generic key/value setter for the store_meta table; this layer stays
    decoupled from what the keys mean (embedder identity, schema version, and
    so on). Upserts on the key, so calling it again for an existing key
    overwrites the value rather than raising a UNIQUE constraint error.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    key : str
        The metadata key (for example "embedding_model").
    value : str
        The value to store; always text.
    """
    with conn:
        conn.execute(
            """INSERT INTO store_meta
            (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
            (key, value),
        )


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    """Read a store-level metadata value by key.

    Generic key/value getter for the store_meta table. Returns the stored
    value as text, or None if the key has never been set.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open database connection.
    key : str
        The metadata key to look up.

    Returns
    -------
    str or None
        The stored value, or None if the key is absent.
    """
    row = conn.execute(
        """SELECT value
            FROM store_meta
            WHERE key = ?
            """,
        (key,),
    ).fetchone()
    return row["value"] if row else None
