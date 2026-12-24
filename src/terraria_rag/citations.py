"""Citation extraction and Markdown source rendering for generated answers."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .chunking import build_url
from .retrieval import Candidate

# Matches the [n] markers the generation prompt asks the model to emit.
_CITATION_RE = re.compile(r"\[(\d+)\]")


def extract_citations(text: str, max_index: int | None = None) -> list[int]:
    """Return unique in-range ``[n]`` markers, in order of first appearance."""
    cited: list[int] = []
    for match in _CITATION_RE.finditer(text or ""):
        index = int(match.group(1))
        if max_index is not None and not (1 <= index <= max_index):
            continue
        if index not in cited:
            cited.append(index)
    return cited


def find_invalid_citations(text: str, max_index: int) -> list[int]:
    """Return every ``[n]`` marker outside ``1..max_index`` (for debugging)."""
    invalid: list[int] = []
    for match in _CITATION_RE.finditer(text or ""):
        index = int(match.group(1))
        if not (1 <= index <= max_index) and index not in invalid:
            invalid.append(index)
    return invalid


def format_sources_markdown(candidates: Sequence[Candidate]) -> str:
    """Deduplicated clickable source list (one bullet per page URL)."""
    seen: set[str] = set()
    lines: list[str] = []
    for candidate in candidates:
        url = candidate.url or build_url(candidate.page_title)
        if url in seen:
            continue
        seen.add(url)
        lines.append(f"- [{candidate.page_title}]({url})")
    return "\n".join(lines)


def citation_summary(passed: int, cited: Sequence[int]) -> str:
    """One-line debug summary: ``Passed: [1..5] | Cited: [1, 3]``."""
    passed_label = f"[1..{passed}]" if passed else "[]"
    cited_label = "[" + ", ".join(str(n) for n in cited) + "]"
    return f"Passed: {passed_label} | Cited: {cited_label}"
