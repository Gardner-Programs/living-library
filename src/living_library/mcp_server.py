"""MCP server: a third interface over the same core as the CLI and REST API.

Exposes the read side of the store as MCP tools so any MCP-capable model can
recall past conversations directly. Write access stays on the CLI and REST API
by design: over MCP a model can recall memory, not mutate it. No storage or
search logic lives here; each tool opens a connection, calls db / search, and
returns JSON-able data.

The tool docstrings below are the schema the model reads to decide when and how
to call each tool, so they are written for that audience.

Launch (normally done by the MCP client, not by hand):
    python -m living_library.mcp_server
or once for every window, as a shared HTTP server (see README, "One shared server"):
    python -m living_library.cli serve_mcp --http   (http://127.0.0.1:8790/mcp)
"""

from mcp.server.mcpserver import MCPServer

from living_library import db, usage
from living_library.context import build_context
from living_library.search import search
from living_library.sections import read_sections as _read_sections

mcp = MCPServer("Living Library")


@mcp.tool()
@usage.logged
def search_memory(
    query: str,
    limit: int = 5,
    sources: list[str] | None = None,
    exclude_sources: list[str] | None = None,
    since: str | None = None,
    strong_only: bool = True,
    semantic: bool = True,
) -> list[dict]:
    """Search the user's stored past conversations and return the best matches.

    Use this to recall earlier conversations by topic or wording, including when
    the user phrases things differently, or the topic came up only deep inside a
    long session. Returns ranked lightweight rows (id, title, summary). When a
    specific section matched, a row also has chunk_id, a ~200-char snippet
    (keyword matches in [brackets]) and position/of (section 14 of 52).

    Recommended flow: search_memory, then read_sections(chunk_id) on the best hit
    to read just that part, then scroll with read_sections(older_id or newer_id)
    if you need more. Use get_conversation (the whole transcript) only as a last
    resort; long sessions are very large.

    Each row has score (higher is better) and matched: "keyword" (every query
    word appears in it) and/or "semantic" (close in meaning). An EMPTY list means
    nothing in memory matches: stop there instead of reading unrelated sessions.
    Pass strong_only=False only to see weak, probably unrelated neighbours.
    semantic=False is keyword-only: faster, for exact names, ids or error text.

    Optional filters: sources / exclude_sources match the start of a
    conversation's source ("claude-code"; "fleet:" is every fleet agent run, most
    of the store). since: "7d", "2w", "12h" or a date like "2026-11-01".
    """
    conn = db.connect()
    try:
        return search(conn, query, limit, sources, exclude_sources, since, strong_only, semantic)
    finally:
        conn.close()


@mcp.tool()
@usage.logged
def get_conversation(conv_id: int) -> dict:
    """Return one full stored conversation by its id, including the transcript.

    Call this after search_memory, with an id from its results, to read the
    complete record (id, title, summary, source, created_at, full_log). Raises
    an error if no conversation has that id.
    """
    conn = db.connect()
    try:
        row = db.get_conversation(conn, conv_id)
        if row is None:
            raise ValueError("No result by that id found.")
        return dict(row)
    finally:
        conn.close()


@mcp.tool()
@usage.logged
def read_sections(chunk_id: int, older: int = 0, newer: int = 0, max_chars: int = 4000) -> dict:
    """Read one section of a stored conversation plus nearby sections, oldest first.

    chunk_id comes from a search_memory result (or a cursor from a previous call).
    older/newer: how many neighbouring sections to include on each side.
    Returns sections (id, position, role, model, content), of (total sections),
    and cursors older_id/newer_id (null at either end): keep scrolling with
    read_sections(older_id, older=2) or read_sections(newer_id, newer=2), with no
    gaps or repeats. max_chars caps the reply by dropping the farthest neighbours
    first, never the requested section; truncated is true when that happened.
    """
    conn = db.connect()
    try:
        result = _read_sections(conn, chunk_id, older, newer, max_chars)
        if result is None:
            raise ValueError("No section by that id found.")
        return result
    finally:
        conn.close()


@mcp.tool()
@usage.logged
def get_message(message_id: int) -> dict:
    """Retrieve one full section by id (same ids as read_sections and older_chunk_ids)."""
    conn = db.connect()
    try:
        row = db.get_message_chunk(conn, message_id)
        if row is None:
            raise ValueError("No message by that id found.")
        return dict(row)
    finally:
        conn.close()


@mcp.tool()
@usage.logged
def get_conversation_context(conv_id: int, recent_turns: int = 6, max_chars: int = 8000) -> dict:
    """Build a compact context: conversation brief, older turn summaries and recent full turns.

    max_chars caps the recent turns: the oldest are dropped first and the newest is
    cut short if it alone is too long; truncated is true when that happened. Read
    more with read_sections(chunk_id) instead of raising the cap.
    """
    conn = db.connect()
    try:
        result = build_context(conn, conv_id, recent_turns, max_chars)
        if result is None:
            raise ValueError("No conversation by that id found.")
        return result
    finally:
        conn.close()


DEFAULT_HTTP_PORT = 8790


def run_mcp(http: bool = False, host: str = "127.0.0.1", port: int = DEFAULT_HTTP_PORT):
    """Ensure the schema exists, then serve the tools over stdio, or over HTTP.

    stdio is one server per client window. HTTP (streamable, stateless) is one
    long-running server every window shares, so the embedding model loads once.
    """
    db.init_db()
    if http:
        import uvicorn

        app = mcp.streamable_http_app(stateless_http=True, json_response=True, host=host)
        uvicorn.run(tag_client_session(app), host=host, port=port, log_level="warning")
    else:
        usage.set_process_session(usage.process_session_id())
        mcp.run()


def tag_client_session(app):
    """ASGI wrapper: record the X-Client-Session header for the call log.

    Windows sharing one HTTP server can't be told apart otherwise; command-tower
    sends one per window. Without the header, calls are logged with no session.
    """

    async def wrapped(scope, receive, send):
        if scope.get("type") == "http":
            for name, value in scope.get("headers", []):
                if name == b"x-client-session":
                    token = usage.client_session.set(value.decode("latin-1")[:100])
                    try:
                        return await app(scope, receive, send)
                    finally:
                        usage.client_session.reset(token)
        return await app(scope, receive, send)

    return wrapped


if __name__ == "__main__":
    run_mcp()
