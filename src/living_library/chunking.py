"""Split a transcript into sections small enough for the embedding model to read.

all-MiniLM-L6-v2 reads about 256 tokens (roughly 1,000 characters) and ignores the
rest, so embedding a whole long turn only embeds its start. Each parsed turn
becomes one section, and a turn longer than WINDOW_THRESHOLD is split into
overlapping windows of about WINDOW_CHARS, one section per window (``part`` 0, 1,
...). A log that doesn't parse into role-labelled turns is windowed as a single
stream, so it is searchable too.
"""

from living_library.messages import parse_messages

WINDOW_THRESHOLD = 1200
WINDOW_CHARS = 1000
WINDOW_OVERLAP = 150
# How far back from a hard cut to look for whitespace, so words stay whole.
_BREAK_SLACK = 200


def window_text(
    text: str,
    size: int = WINDOW_CHARS,
    overlap: int = WINDOW_OVERLAP,
    threshold: int = WINDOW_THRESHOLD,
) -> list[str]:
    """Split ``text`` into overlapping windows, or return it whole if it is short.

    Windows end at whitespace (a newline if one is near) when one falls within the
    last ``_BREAK_SLACK`` characters, and the next window starts ``overlap``
    characters before the previous end, also moved to a word start.

    Parameters
    ----------
    text : str
        The text to split.
    size : int, optional
        Target window length in characters.
    overlap : int, optional
        Characters shared by neighbouring windows, so a phrase on a boundary is
        whole in at least one of them.
    threshold : int, optional
        Texts up to this length are returned as a single window.

    Returns
    -------
    list[str]
        The windows in order; ``[text]`` when no split is needed.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    if len(text) <= threshold:
        return [text]
    windows = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + size, length)
        if end < length:
            floor = max(start + size - _BREAK_SLACK, start + 1)
            newline = text.rfind("\n", floor, end)
            space = newline if newline != -1 else text.rfind(" ", floor, end)
            if space != -1:
                end = space
        windows.append(text[start:end].strip())
        if end >= length:
            break
        next_start = max(end - overlap, start + 1)
        # Begin the next window on a word boundary rather than mid-word.
        boundary = text.find(" ", next_start, end)
        if boundary != -1:
            next_start = boundary + 1
        start = next_start
    return [window for window in windows if window]


def split_sections(full_log: str) -> list[dict]:
    """Turn a transcript into ordered sections without summaries.

    Returns dicts with ``turn_index``, ``part``, ``role``, ``model`` and
    ``content``. Sections are ordered by (turn_index, part), which is also their
    reading order.
    """
    messages = parse_messages(full_log)
    if not messages:
        if not full_log.strip():
            return []
        messages = [{"role": None, "model": None, "content": full_log}]
    sections = []
    for turn_index, message in enumerate(messages):
        content = message["content"] or ""
        for part, window in enumerate(window_text(content) if content.strip() else [content]):
            sections.append(
                {
                    "turn_index": turn_index,
                    "part": part,
                    "role": message["role"],
                    "model": message["model"],
                    "content": window,
                }
            )
    return sections


def build_chunks(full_log: str, summarize=None) -> list[dict]:
    """Split a transcript into sections, each with a short local summary.

    ``summarize`` defaults to the configured summarizer (LIVING_LIBRARY_SUMMARIZER).
    The auto-save hook passes the offline extractive one on its fast path.
    """
    if summarize is None:
        from living_library.summarizers import summarize
    sections = split_sections(full_log)
    for section in sections:
        section["summary"] = summarize(section["content"])
    return sections
