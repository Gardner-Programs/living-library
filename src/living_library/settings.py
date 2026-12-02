"""Environment settings. LIVING_LIBRARY_<NAME> wins; the pre-rename AKASHIC_<NAME> still works.

A ``.env`` file is loaded once at import: LIVING_LIBRARY_* / AKASHIC_* keys from
the current folder's ``.env``, then everything in the repo root's ``.env``. It never
overrides a variable that is already set, so hook and MCP configs that pass
variables explicitly keep working unchanged.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


OWN_PREFIXES = ("LIVING_LIBRARY_", "AKASHIC_")


def load_dotenv(path: Path, prefixes: tuple[str, ...] | None = None) -> list[str]:
    """Set KEY=VALUE lines from ``path`` that are not already in the environment.

    Blank lines and ``#`` comments are skipped, an optional ``export `` prefix is
    allowed, and matching single or double quotes around a value are removed.
    With ``prefixes``, only keys starting with one of them are taken. Returns the
    names that were set. A missing file is a no-op.
    """
    if not path.is_file():
        return []
    loaded = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if prefixes and not key.startswith(prefixes):
            continue
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def _load_default_dotenv() -> None:
    """Load the current folder's .env (our keys only), then the repo root's .env.

    The hook and MCP server run in whatever folder a Claude Code session is in, so
    the current folder's .env usually belongs to some other project. Only
    LIVING_LIBRARY_* / AKASHIC_* keys are taken from it, so that project's API keys
    and connection strings never enter this process. The repo's own .env is
    trusted in full.
    """
    if os.environ.get("LIVING_LIBRARY_NO_DOTENV"):
        return
    root = (REPO_ROOT / ".env").resolve()
    here = (Path.cwd() / ".env").resolve()
    if here != root:
        load_dotenv(here, OWN_PREFIXES)
    load_dotenv(root)


def env(name, default=None):
    """Read LIVING_LIBRARY_<name>, falling back to the old AKASHIC_<name>, then default."""
    return os.environ.get(f"LIVING_LIBRARY_{name}", os.environ.get(f"AKASHIC_{name}", default))


def resolve_db_path(value: str) -> str:
    """Expand ``~`` and anchor a relative database path at the repo root, not the cwd.

    A relative LIVING_LIBRARY_DB_PATH used to resolve against whatever folder the
    command ran from, which silently created a second, empty store.
    """
    if value == ":memory:":
        return value
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path)


_load_default_dotenv()
