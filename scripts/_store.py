"""Shared read-only helpers for the scripts in this folder (not a script itself)."""

import os
import sqlite3
from pathlib import Path


def db_path() -> Path:
    """Same lookup order as the service: LIVING_LIBRARY_DB_PATH, old AKASHIC_DB_PATH, then ~/.akashic."""
    value = os.environ.get("LIVING_LIBRARY_DB_PATH") or os.environ.get("AKASHIC_DB_PATH")
    return Path(value).expanduser() if value else Path.home() / ".akashic" / "akashic.db"


def open_ro(path: Path) -> sqlite3.Connection:
    """Open the store read-only; never creates or changes it."""
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)


def count(conn: sqlite3.Connection, table: str) -> int | None:
    """Row count of a fixed table name, or None if the table does not exist."""
    try:
        return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]  # noqa: S608 - table is a literal below
    except sqlite3.OperationalError:
        return None
