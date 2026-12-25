"""Citation extraction and Markdown source rendering for generated answers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .chunking import build_url
from .retrieval import Candidate

# Matches the [n] markers the generation prompt asks the model to emit.
_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class SourceRef:
    """Minimal source metadata for rendering numbered Markdown source links."""

    page_title: str
    section_title: str = ""
    url: str = ""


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


def normalize_citations(
    text: str,
    max_index: int,
) -> tuple[str, tuple[int, ...]]:
    """Renumber valid ``[n]`` markers in order of first appearance.

    Returns ``(renumbered_text, source_indices)`` where ``source_indices`` are
    the original 1-based context indices in citation order. Out-of-range
    markers are left untouched for invalid-citation reporting.
    """
    mapping: dict[int, int] = {}
    source_indices: list[int] = []

    def _replace(match: re.Match[str]) -> str:
        original = int(match.group(1))
        if not (1 <= original <= max_index):
            return match.group(0)
        if original not in mapping:
            source_indices.append(original)
            mapping[original] = len(source_indices)
        return f"[{mapping[original]}]"

    normalized = _CITATION_RE.sub(_replace, text or "")
    return normalized, tuple(source_indices)


def format_sources_markdown(
    candidates: Sequence[Candidate | SourceRef],
) -> str:
    """Numbered clickable source list aligned with ``[Source n]`` contexts.

    Pass only the cited candidates in citation order so the listed numbers
    match the normalized ``[n]`` markers in the answer.
    """
    lines: list[str] = []
    for index, candidate in enumerate(candidates, start=1):
        url = candidate.url or build_url(candidate.page_title)
        label = candidate.page_title
        section = candidate.section_title.strip()
        if section and section != candidate.page_title:
            label = f"{label} — {section}"
        lines.append(f"- **[{index}]** [{label}]({url})")
    return "\n".join(lines)


def citation_summary(passed: int, cited: Sequence[int]) -> str:
    """One-line debug summary: ``Passed: [1..5] | Cited: [1, 3]``."""
    passed_label = f"[1..{passed}]" if passed else "[]"
    cited_label = "[" + ", ".join(str(n) for n in cited) + "]"
    return f"Passed: {passed_label} | Cited: {cited_label}"
