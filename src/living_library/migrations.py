"""Forward-only schema migrations for existing SQLite stores."""

import sqlite3


def migration_1(conn: sqlite3.Connection) -> None:
    """Add summarizer provenance introduced after the original schema."""
    conn.execute("ALTER TABLE conversations ADD COLUMN summarizer TEXT")


def migration_2(conn: sqlite3.Connection) -> None:
    """Add Claude session upsert and cross-session thread identifiers."""
    conn.execute("ALTER TABLE conversations ADD COLUMN session_id TEXT")
    conn.execute("CREATE UNIQUE INDEX conversations_session_id ON conversations(session_id)")
    conn.execute("ALTER TABLE conversations ADD COLUMN thread_id TEXT")


def migration_3(conn: sqlite3.Connection) -> None:
    """Add locally generated, individually retrievable message summaries."""
    conn.execute(
        """CREATE TABLE message_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            turn_index INTEGER NOT NULL,
            summary TEXT NOT NULL,
            content TEXT NOT NULL,
            UNIQUE (conversation_id, turn_index)
        )"""
    )


def migration_4(conn: sqlite3.Connection) -> None:
    """Let one long turn be stored as several overlapping sections (windows).

    Adds ``part`` (window number within a turn) plus the turn's ``role`` and
    ``model`` so a section can be shown without joining back to ``messages``
    (logs that don't parse into turns have no messages rows). SQLite can't change
    a UNIQUE constraint in place, so the table is rebuilt and rows copied.
    """
    conn.execute(
        """CREATE TABLE message_chunks_v4 (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            turn_index      INTEGER NOT NULL,
            part            INTEGER NOT NULL DEFAULT 0,
            role            TEXT,
            model           TEXT,
            summary         TEXT NOT NULL,
            content         TEXT NOT NULL,
            UNIQUE (conversation_id, turn_index, part)
        )"""
    )
    conn.execute(
        """INSERT INTO message_chunks_v4
            (id, conversation_id, turn_index, part, role, model, summary, content)
        SELECT c.id, c.conversation_id, c.turn_index, 0, m.role, m.model, c.summary, c.content
        FROM message_chunks c
        LEFT JOIN messages m
          ON m.conversation_id = c.conversation_id AND m.turn_index = c.turn_index"""
    )
    conn.execute("DROP TABLE message_chunks")
    conn.execute("ALTER TABLE message_chunks_v4 RENAME TO message_chunks")


CHUNK_SEARCH_STATEMENTS = (
    """CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        summary,
        content,
        content = 'message_chunks',
        content_rowid = 'id'
    )""",
    """CREATE TRIGGER IF NOT EXISTS message_chunks_ai AFTER INSERT ON message_chunks BEGIN
        INSERT INTO chunks_fts(rowid, summary, content) VALUES (new.id, new.summary, new.content);
    END""",
    """CREATE TRIGGER IF NOT EXISTS message_chunks_ad AFTER DELETE ON message_chunks BEGIN
        INSERT INTO chunks_fts(chunks_fts, rowid, summary, content)
        VALUES ('delete', old.id, old.summary, old.content);
    END""",
    """CREATE TRIGGER IF NOT EXISTS message_chunks_au AFTER UPDATE ON message_chunks BEGIN
        INSERT INTO chunks_fts(chunks_fts, rowid, summary, content)
        VALUES ('delete', old.id, old.summary, old.content);
        INSERT INTO chunks_fts(rowid, summary, content) VALUES (new.id, new.summary, new.content);
    END""",
)


def migration_5(conn: sqlite3.Connection) -> None:
    """Index sections for search: keyword (FTS5 over summary and content) and vectors.

    The vector table uses the store's recorded embedding dimension, so a store
    that was re-embedded onto another model gets matching section vectors.
    Section vectors start empty; ``rechunk`` fills them.
    """
    for statement in CHUNK_SEARCH_STATEMENTS:
        conn.execute(statement)
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
    dim = 384
    if _table_exists(conn, "store_meta"):
        row = conn.execute("SELECT value FROM store_meta WHERE key = 'embedding_dim'").fetchone()
        if row:
            dim = int(row[0])
    conn.execute(
        f"""CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vectors USING vec0(
            chunk_id INTEGER PRIMARY KEY,
            embedding FLOAT[{dim}]
        )"""
    )


MIGRATIONS = (
    (1, migration_1),
    (2, migration_2),
    (3, migration_3),
    (4, migration_4),
    (5, migration_5),
)
LATEST_VERSION = MIGRATIONS[-1][0]


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def infer_version(conn: sqlite3.Connection) -> int | None:
    """Classify an unversioned store by its tables and columns.

    Returns None for an empty database (no conversations table), which the
    caller treats as fresh: schema.sql builds it at the latest version.
    """
    if not _table_exists(conn, "conversations"):
        return None
    if _table_exists(conn, "chunks_fts"):
        return 5
    if _table_exists(conn, "message_chunks"):
        return 4 if "part" in _columns(conn, "message_chunks") else 3
    columns = _columns(conn, "conversations")
    if "session_id" in columns:
        return 2
    if "summarizer" in columns:
        return 1
    return 0
