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


def _summarize_subset(rows: Sequence[Mapping], recall_k: int) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    dense = [row.get("dense_rank") for row in rows]
    lexical = [row.get("lexical_rank") for row in rows]
    fused = [row.get("fused_rank") for row in rows]
    rerank = [row.get("rerank_rank") for row in rows]
    context = [row.get("context_rank") for row in rows]
    return {
        "n": n,
        f"dense_hit@{recall_k}": sum(hit_at_k(rank, recall_k) for rank in dense) / n,
        f"lexical_hit@{recall_k}": sum(hit_at_k(rank, recall_k) for rank in lexical)
        / n,
        f"fused_hit@{recall_k}": sum(hit_at_k(rank, recall_k) for rank in fused) / n,
        "rerank_hit": sum(rank is not None for rank in rerank) / n,
        "context_hit": sum(rank is not None for rank in context) / n,
        "dense_mrr": mean_reciprocal_rank(dense),
        "lexical_mrr": mean_reciprocal_rank(lexical),
        "fused_mrr": mean_reciprocal_rank(fused),
        "rerank_mrr": mean_reciprocal_rank(rerank),
        "context_mrr": mean_reciprocal_rank(context),
    }


def summarize_retrieval_results(
    rows: Sequence[Mapping],
    *,
    recall_k: int = 20,
) -> dict[str, dict]:
    """Summarize answerable retrieval rows overall and per difficulty tier."""
    answerable = [row for row in rows if row.get("answerable")]
    result = {"all": _summarize_subset(answerable, recall_k)}
    for tier in ("easy", "hard"):
        subset = [row for row in answerable if row.get("difficulty") == tier]
        result[tier] = _summarize_subset(subset, recall_k)
    return result
