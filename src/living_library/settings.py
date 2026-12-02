"""Environment settings. LIVING_LIBRARY_<NAME> wins; the pre-rename AKASHIC_<NAME> still works.

A ``.env`` file is loaded once at import, from the current folder and then the repo
root. It never overrides a variable that is already set, so hook and MCP configs
that pass variables explicitly keep working unchanged.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path) -> list[str]:
    """Set KEY=VALUE lines from ``path`` that are not already in the environment.

    Blank lines and ``#`` comments are skipped, an optional ``export `` prefix is
    allowed, and matching single or double quotes around a value are removed.
    Returns the names that were set. A missing file is a no-op.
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
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def _load_default_dotenv() -> None:
    if os.environ.get("LIVING_LIBRARY_NO_DOTENV"):
        return
    seen = set()
    for folder in (Path.cwd(), REPO_ROOT):
        path = (folder / ".env").resolve()
        if path not in seen:
            seen.add(path)
            load_dotenv(path)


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
