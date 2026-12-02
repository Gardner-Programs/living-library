-- Living Library schema (SQLite)
-- Two-tier retrieval: search lightweight summaries first, load full transcript only on a match.

-- One row per stored conversation.
CREATE TABLE IF NOT EXISTS conversations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL,
    summary     TEXT,                          -- generated once at ingest time
    source      TEXT,                          -- which model/app it came from (claude, gemini, ollama, ...)
    summarizer  TEXT,                          -- which summarizer backend produced the summary
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    session_id  TEXT UNIQUE,                   -- per-session upsert key for auto-save (NULL for manual saves)
    thread_id   TEXT,                          -- logical conversation spanning sessions/models (NULL = own thread)
    full_log    TEXT NOT NULL                  -- the complete transcript
);

-- Tags, many-to-many with conversations.
CREATE TABLE IF NOT EXISTS tags (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    name  TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS conversation_tags (
    conversation_id  INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    tag_id           INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    PRIMARY KEY (conversation_id, tag_id)
);

CREATE TABLE IF NOT EXISTS store_meta (
    key    TEXT PRIMARY KEY NOT NULL,
    value  TEXT NOT NULL
);

-- Derived turn structure. full_log remains the canonical transcript.
CREATE TABLE IF NOT EXISTS messages (
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    turn_index      INTEGER NOT NULL,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    model           TEXT,
    PRIMARY KEY (conversation_id, turn_index)
);

-- Per-turn summaries are derived from messages; full_log remains authoritative.
-- A turn longer than the embedding model can read is split into overlapping windows,
-- one row per window (part 0, 1, ...). Unparsed logs are windowed as one stream (turn 0).
CREATE TABLE IF NOT EXISTS message_chunks (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    turn_index      INTEGER NOT NULL,
    part            INTEGER NOT NULL DEFAULT 0,
    role            TEXT,
    model           TEXT,
    summary         TEXT NOT NULL,
    content         TEXT NOT NULL,
    UNIQUE (conversation_id, turn_index, part)
);

-- Full-text search over title + summary (keyword search, high precision).
-- Kept in sync with conversations by the three triggers below (insert/delete/update).
CREATE VIRTUAL TABLE IF NOT EXISTS conversations_fts USING fts5(
    title,
    summary,
    content = 'conversations',
    content_rowid = 'id'
);

CREATE TRIGGER IF NOT EXISTS conversations_ai
AFTER INSERT ON conversations
BEGIN
    INSERT INTO conversations_fts(rowid, title, summary)
    VALUES (new.id, new.title, new.summary);
END;

CREATE TRIGGER IF NOT EXISTS conversations_ad
AFTER DELETE ON conversations
BEGIN
    INSERT INTO conversations_fts(conversations_fts, rowid, title, summary)
    VALUES ('delete', old.id, old.title, old.summary);
END;

CREATE TRIGGER IF NOT EXISTS conversations_au
AFTER UPDATE ON conversations
BEGIN
    INSERT INTO conversations_fts(conversations_fts, rowid, title, summary)
    VALUES ('delete', old.id, old.title, old.summary);
    INSERT INTO conversations_fts(rowid, title, summary)
    VALUES (new.id, new.title, new.summary);
END;

-- Keyword search over sections (summary and full text), so a rare word deep in a
-- long session is found. Kept in sync with message_chunks by the triggers below.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    summary,
    content,
    content = 'message_chunks',
    content_rowid = 'id'
);

CREATE TRIGGER IF NOT EXISTS message_chunks_ai AFTER INSERT ON message_chunks BEGIN
    INSERT INTO chunks_fts(rowid, summary, content) VALUES (new.id, new.summary, new.content);
END;

CREATE TRIGGER IF NOT EXISTS message_chunks_ad AFTER DELETE ON message_chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, summary, content)
    VALUES ('delete', old.id, old.summary, old.content);
END;

CREATE TRIGGER IF NOT EXISTS message_chunks_au AFTER UPDATE ON message_chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, summary, content)
    VALUES ('delete', old.id, old.summary, old.content);
    INSERT INTO chunks_fts(rowid, summary, content) VALUES (new.id, new.summary, new.content);
END;

-- Semantic search over each section's text (not its summary: sections fit the model).
-- vec0 has no foreign keys, so db.write_message_chunks removes these rows itself.
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vectors USING vec0(
    chunk_id INTEGER PRIMARY KEY,
    embedding FLOAT[384]
);

CREATE VIRTUAL TABLE IF NOT EXISTS summary_vectors USING vec0(
    conversation_id INTEGER PRIMARY KEY,
    embedding FLOAT[384]
);

-- Semantic search over summary embeddings (vector similarity, high recall).
-- Requires the sqlite-vec extension to be loaded at connection time.
-- TODO: set the dimension to match your chosen embedding model
--       (all-MiniLM-L6-v2 = 384). Keep one model for the whole DB.
