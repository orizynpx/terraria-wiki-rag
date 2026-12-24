"""Retrieval evaluation helpers: first relevant rank, hit@k, MRR."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence


def first_relevant_rank(
    page_titles: Iterable[str],
    expected_pages: Sequence[str],
) -> int | None:
    """Return the 1-based rank of the first expected page, or ``None``."""
    expected = set(expected_pages)
    if not expected:
        return None
    for rank, page_title in enumerate(page_titles, start=1):
        if page_title in expected:
            return rank
    return None


def records_page_rank(
    records: Sequence[Mapping],
    expected_pages: Sequence[str],
    *,
    page_field: str = "page_title",
) -> int | None:
    """Compute first relevant rank directly from retrieval result dicts."""
    return first_relevant_rank(
        (str(record.get(page_field, "")) for record in records),
        expected_pages,
    )


def hit_at_k(rank: int | None, k: int) -> bool:
    """True when a 1-based rank falls within the top ``k``."""
    return rank is not None and 1 <= rank <= k


def reciprocal_rank(rank: int | None) -> float:
    """Reciprocal rank, or 0.0 for a miss."""
    return 1.0 / rank if rank else 0.0


def mean_reciprocal_rank(ranks: Iterable[int | None]) -> float:
    """MRR over answerable queries represented by their first relevant ranks."""
    values = [reciprocal_rank(rank) for rank in ranks]
    return sum(values) / len(values) if values else 0.0
