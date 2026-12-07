"""Summarization: condense a conversation into the short text search ranks over.

One configurable seam (LIVING_LIBRARY_SUMMARIZER), shaped like the embedder's. But
unlike the embedder, the summarizer may change freely between saves, so its
identity is recorded per conversation, not once per store. The default is a
local, offline, dependency-free extractive summarizer so a fresh clone and CI
work with no external services; other backends (for example Ollama) plug in
behind this same seam, selected by the env var.
"""

import json
import re
import urllib.request

import numpy as np

from living_library.embeddings import embed
from living_library.settings import env

# Active summarizer, as "backend" or "backend:detail" (e.g. "ollama:llama3").
# Also the value recorded as per-conversation provenance at ingest time.
SUMMARIZER = env("SUMMARIZER", "extractive")
OLLAMA_HOST = env("OLLAMA_HOST", "http://localhost:11434").rstrip("/")

# Character budget for the extractive lead summary.
SUMMARY_MAX_CHARS = 300
# Ollama is asked for a short summary, but some models are verbose. This cap is
# intentionally generous and only applied at a sentence boundary.
OLLAMA_SUMMARY_MAX_CHARS = 1200
# Seconds to wait on Ollama before failing loud (the titler uses the same 300 s).
OLLAMA_TIMEOUT_S = float(env("OLLAMA_TIMEOUT_S", "300"))
MIN_EXTRACTIVE_UNIT_CHARS = 20


def summarize(full_log: str) -> str:
    """Summarize a conversation using the configured backend.

    Reads SUMMARIZER (a "backend[:detail]" string), routes to the matching
    backend, and returns its summary. Should fail loud if the configured
    backend is unknown or unavailable, rather than silently storing a degraded
    summary that then gets embedded and indexed.

    Parameters
    ----------
    full_log : str
        The complete conversation transcript.

    Returns
    -------
    str
        A short summary of the conversation.
    """
    backend, _, detail = SUMMARIZER.partition(":")
    if backend == "extractive":
        return _extractive(full_log)
    elif backend == "ollama":
        return _ollama(full_log, detail)
    else:
        raise ValueError("Extraction method not recognized.")


def _extractive(full_log: str) -> str:
    """Lead-sentence extractive summary: no model, deterministic, offline.

    Take leading sentences up to SUMMARY_MAX_CHARS, stopping on a sentence
    boundary so the summary never cuts off mid-word. This is the default
    backend and the one tests run against.

    Parameters
    ----------
    full_log : str
        The complete conversation transcript.

    Returns
    -------
    str
        The lead-sentence summary.
    """

    sentences = _extractive_units(full_log)
    if not sentences:
        return ""
    if len(sentences) <= 1:
        return " ".join(sentences)[:SUMMARY_MAX_CHARS]
    sentences_vectors = [embed(sen) for sen in sentences]
    matrix = np.array(sentences_vectors)
    centroid = matrix.mean(axis=0)
    dots = matrix @ centroid
    row_norms = np.linalg.norm(matrix, axis=1)
    centroid_norm = np.linalg.norm(centroid)
    scores = dots / (row_norms * centroid_norm)
    ranked_idx = np.argsort(scores)[::-1]
    selected = []
    current_len = 0
    for idx in ranked_idx:
        current_sen = sentences[idx]
        if current_len + len(current_sen) <= SUMMARY_MAX_CHARS:
            selected.append(idx)
            current_len += len(current_sen) + 1
    if len(selected) == 0:
        return sentences[ranked_idx[0]][:SUMMARY_MAX_CHARS]
    return " ".join(sentences[i] for i in sorted(selected))


MIN_EXTRACTIVE_UNIT_WORDS = 4
_SKIPPED_ROLES = re.compile(r"^\s*(?:System|Tool)(?:\s+\[model=[^\]]+\])?\s*:", re.IGNORECASE)
_SPOKEN_ROLES = re.compile(r"^\s*(?:User|Assistant)(?:\s+\[model=[^\]]+\])?\s*:", re.IGNORECASE)
# Lines that are machinery rather than conversation: harness caveats, command
# wrappers, stderr dumps, token/cost footers, timestamped log lines, and the
# role preamble of an agent prompt.
_BOILERPLATE = re.compile(
    r"^\s*(?:Caveat:|<[a-z-]+>|</[a-z-]+>|\[stderr\]|Tokens:\s|Warning:\s|Cost:\s"
    r"|\d{4}-\d{2}-\d{2}T\d{2}:\d{2}"
    r"|You are (?:an?|the) [\w -]{0,40}(?:agent|assistant|engineer|model|bot)\b)",
    re.IGNORECASE,
)


def _clean_markdown(line: str) -> str:
    """Drop inline markdown so it doesn't leak into summaries and titles."""
    line = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", line)  # links and images
    line = re.sub(r"(\*\*|__|`)", "", line)
    line = re.sub(r"(?<!\w)\*(?=\S)|(?<=\S)\*(?!\w)", "", line)  # *emphasis*
    return line


def _prose_lines(full_log: str) -> list[str]:
    """Lines worth summarizing: no code blocks, system/tool turns or boilerplate."""
    lines = []
    in_fence = False
    skipping_turn = False
    for line in full_log.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if _SKIPPED_ROLES.match(line):
            skipping_turn = True
            continue
        if _SPOKEN_ROLES.match(line):
            skipping_turn = False
            line = _SPOKEN_ROLES.sub("", line, count=1)
        if skipping_turn or _BOILERPLATE.match(line):
            continue
        lines.append(_clean_markdown(line))
    return lines


def _is_whole_sentence(unit: str) -> bool:
    """Reject fragments: too few words, or text that starts mid-sentence."""
    if len(unit.split()) < MIN_EXTRACTIVE_UNIT_WORDS:
        return False
    first = unit[0]
    return not (first.islower() or first in ",;:)]}.-")


def _extractive_units(full_log: str) -> list[str]:
    """Split prose within lines/turns and discard structural fragments."""
    units = []
    seen = set()
    prose = _prose_lines(full_log)
    for line in prose:
        # Markdown headings are labels for the content that follows, not
        # sentence candidates, even when the heading itself is long.
        if re.match(r"^\s*#{1,6}\s+", line):
            continue
        line = re.sub(r"^\s*(?:User|Assistant)\s*:\s*", "", line, flags=re.IGNORECASE)
        line = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", line)
        # A heading marker is formatting, while its text may still be useful.
        line = re.sub(r"^\s*#+\s*", "", line)
        for unit in re.split(r"(?<=[.?!])\s+", line.strip()):
            unit = unit.strip()
            # Repeated lines (retry loops, "rate limited" spam) count once.
            if len(unit) >= MIN_EXTRACTIVE_UNIT_CHARS and _is_whole_sentence(unit) and unit not in seen:
                seen.add(unit)
                units.append(unit)
    if not units:
        # Keep short, meaningful inputs usable, while punctuation-only labels
        # and markers still disappear.
        fragments = []
        for line in prose:
            if not line.strip() or re.match(r"^\s*#{1,6}\s+", line):
                continue
            line = re.sub(r"^\s*(?:User|Assistant)\s*:\s*", "", line.strip(), flags=re.IGNORECASE)
            line = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", line)
            fragments.append(line.strip())
        if len(fragments) == 1 and re.search(r"[A-Za-z]{3}", fragments[0]):
            return fragments
    return units


def _ollama(full_log: str, model: str) -> str:
    """Abstractive summary via a local Ollama model, behind the same seam.

    Fail loud (raise) if Ollama is unreachable or the request fails, so a
    misconfigured backend surfaces instead of quietly degrading the store.

    Parameters
    ----------
    full_log : str
        The complete conversation transcript.
    model : str
        The Ollama model name (the "detail" part of the SUMMARIZER value).

    Returns
    -------
    str
        The model's summary of the conversation.
    """
    prompt = (
        f"Summarize this conversation for a future LLM agents use only two to three sentences. \n\n{full_log}"
    )
    payload = {"model": model, "prompt": prompt, "stream": False}
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(  # noqa: S310 - OLLAMA_HOST is operator config (http)
        f"{OLLAMA_HOST}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT_S) as response:  # noqa: S310 - OLLAMA_HOST is operator config (http)
            return _soft_cap_ollama(json.load(response)["response"])
    except urllib.error.URLError as e:
        raise RuntimeError(f"Ollama unreachable at {OLLAMA_HOST}, is it running?") from e


def _soft_cap_ollama(summary: str) -> str:
    """Trim verbose output at the last sentence boundary within the soft cap."""
    summary = summary.strip()
    if len(summary) <= OLLAMA_SUMMARY_MAX_CHARS:
        return summary
    boundaries = list(re.finditer(r"[.!?](?:[\"')\]]*)?(?=\s|$)", summary))
    if not boundaries:
        return summary
    within_cap = [boundary for boundary in boundaries if boundary.end() <= OLLAMA_SUMMARY_MAX_CHARS]
    # Preserve at least one complete sentence when the first sentence itself
    # runs past the cap. This keeps the cap soft without retaining all later text.
    boundary = within_cap[-1] if within_cap else boundaries[0]
    return summary[: boundary.end()].rstrip()
