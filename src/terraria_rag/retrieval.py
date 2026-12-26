"""Retrieval helpers: RRF fusion, page cap, reranking, token budget, contexts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TypeVar

from .config import RETRIEVAL, RetrievalConfig

T = TypeVar("T", bound=Hashable)


@dataclass(frozen=True)
class Candidate:
    """A retrieved chunk, before or after fusion and reranking."""

    row_id: int
    page_title: str
    section_title: str
    text: str
    token_count: int
    url: str = ""
    score: float = 0.0
    source: str = "dense"  # "dense" | "lexical" | "rrf" | "rerank"
    chunk_id: str = ""
    chunk_type: str = "prose"
    dense_rank: int | None = None
    lexical_rank: int | None = None
    fused_rank: int | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None


def rrf_fuse(
    rankings: Mapping[str, Sequence[T]],
    *,
    k: int = RETRIEVAL.rrf_k,
) -> list[tuple[T, float]]:
    """Reciprocal Rank Fusion of named ranked lists (rank starts at 1).

    Returns ``(key, score)`` sorted by descending score. Ties break by
    ``repr(key)`` so repeated runs are deterministic.
    """
    if k <= 0:
        raise ValueError("RRF k must be positive")
    scores: dict[T, float] = {}
    for ranked in rankings.values():
        seen: set[T] = set()
        rank = 0
        for key in ranked:
            if key in seen:  # duplicate keys in one ranking don't earn extra score
                continue
            seen.add(key)
            rank += 1
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], repr(item[0])))


def _record_key(record: Mapping) -> str:
    chunk_id = record.get("chunk_id")
    if chunk_id:
        return str(chunk_id)
    return f"row:{record.get('row_id', '')}"


def candidate_from_record(
    record: Mapping,
    *,
    source: str = "fused",
    score: float = 0.0,
    dense_rank: int | None = None,
    lexical_rank: int | None = None,
    fused_rank: int | None = None,
) -> Candidate:
    """Convert a LanceDB/Parquet row dict into a retrieval ``Candidate``."""
    return Candidate(
        row_id=int(record.get("row_id", 0) or 0),
        page_title=str(record.get("page_title", "")),
        section_title=str(record.get("section_title", "")),
        text=str(record.get("text", "")),
        token_count=int(record.get("token_count", 0) or 0),
        url=str(record.get("url", "") or ""),
        score=float(score),
        source=source,
        chunk_id=str(record.get("chunk_id", "") or ""),
        chunk_type=str(record.get("chunk_type", "prose") or "prose"),
        dense_rank=dense_rank,
        lexical_rank=lexical_rank,
        fused_rank=fused_rank,
    )


def fuse_branch_records(
    dense_records: Sequence[Mapping],
    lexical_records: Sequence[Mapping],
    *,
    config: RetrievalConfig = RETRIEVAL,
) -> list[Candidate]:
    """Fuse dense and lexical DB records with RRF and retain rank provenance."""
    dense_keys: list[str] = []
    lexical_keys: list[str] = []
    records: dict[str, Mapping] = {}

    for key_list, branch_records in (
        (dense_keys, dense_records),
        (lexical_keys, lexical_records),
    ):
        seen: set[str] = set()
        for record in branch_records:
            key = _record_key(record)
            if key in seen:
                continue
            seen.add(key)
            key_list.append(key)
            records.setdefault(key, record)

    dense_ranks = {key: rank for rank, key in enumerate(dense_keys, start=1)}
    lexical_ranks = {key: rank for rank, key in enumerate(lexical_keys, start=1)}
    fused = rrf_fuse({"dense": dense_keys, "lexical": lexical_keys}, k=config.rrf_k)

    candidates: list[Candidate] = []
    for fused_rank, (key, score) in enumerate(fused, start=1):
        candidates.append(
            candidate_from_record(
                records[key],
                source="rrf",
                score=score,
                dense_rank=dense_ranks.get(key),
                lexical_rank=lexical_ranks.get(key),
                fused_rank=fused_rank,
            )
        )
    return candidates


def collapse_by_page(
    candidates: Iterable[Candidate],
    *,
    max_per_page: int = RETRIEVAL.max_chunks_per_page,
) -> list[Candidate]:
    """Keep at most ``max_per_page`` chunks from each page, preserving order."""
    if max_per_page <= 0:
        raise ValueError("max_per_page must be positive")
    kept: list[Candidate] = []
    per_page: Counter[str] = Counter()
    for candidate in candidates:
        if per_page[candidate.page_title] >= max_per_page:
            continue
        per_page[candidate.page_title] += 1
        kept.append(candidate)
    return kept


def rerank_candidates(
    candidates: Sequence[Candidate],
    scores: Sequence[float],
) -> list[Candidate]:
    """Sort candidates by reranker score with deterministic tie-breaking."""
    if len(candidates) != len(scores):
        raise ValueError("candidates and scores must have the same length")
    indexed = list(enumerate(zip(candidates, scores)))
    indexed.sort(
        key=lambda item: (
            -float(item[1][1]),
            item[1][0].fused_rank
            if item[1][0].fused_rank is not None
            else item[0],
            item[1][0].chunk_id or repr(item[1][0].row_id),
        )
    )
    ranked: list[Candidate] = []
    for rank, (_, (candidate, score)) in enumerate(indexed, start=1):
        ranked.append(
            replace(
                candidate,
                source="rerank",
                score=float(score),
                rerank_score=float(score),
                rerank_rank=rank,
            )
        )
    return ranked


def anchor_fused_candidates(
    fused: Sequence[Candidate],
    reranked: Sequence[Candidate],
    *,
    top_n: int = RETRIEVAL.preserve_fused_top_n,
) -> list[Candidate]:
    """Place the top fused candidates first, then the reranked remainder.

    Cross-encoder rerankers can demote strong hybrid hits; keeping a small
    frozen anchor from the fused ranking protects those candidates before the
    final page/token selection.
    """
    if top_n <= 0:
        return list(reranked)
    protected = list(fused[:top_n])
    protected_keys = {
        candidate.chunk_id or f"row:{candidate.row_id}" for candidate in protected
    }
    ordered = list(protected)
    for candidate in reranked:
        key = candidate.chunk_id or f"row:{candidate.row_id}"
        if key not in protected_keys:
            ordered.append(candidate)
    return ordered


def select_contexts(
    candidates: Iterable[Candidate],
    config: RetrievalConfig = RETRIEVAL,
) -> list[Candidate]:
    """Apply the per-page cap, chunk cap, and hard token budget in rank order.

    A chunk that would exceed the token budget is skipped rather than
    truncated; later, smaller chunks may still be selected.
    """
    selected: list[Candidate] = []
    per_page: Counter[str] = Counter()
    used_tokens = 0

    for candidate in candidates:
        if len(selected) >= config.max_context_chunks:
            break
        if per_page[candidate.page_title] >= config.max_chunks_per_page:
            continue
        if used_tokens + candidate.token_count > config.max_context_tokens:
            continue
        selected.append(candidate)
        per_page[candidate.page_title] += 1
        used_tokens += candidate.token_count

    return selected


def _candidate_key(candidate: Candidate) -> str:
    return candidate.chunk_id or f"row:{candidate.row_id}"


def _is_intro_or_stat_chunk(candidate: Candidate) -> bool:
    section = candidate.section_title.strip().casefold()
    return section == "introduction" or section.startswith(
        ("stats", "statistics", "base stats", "item stats")
    )


def select_contexts_with_named_pages(
    candidates: Sequence[Candidate],
    named_pages: Sequence[str],
    *,
    config: RetrievalConfig = RETRIEVAL,
) -> list[Candidate]:
    """Select contexts, then guarantee stat-bearing coverage for named pages.

    Used for comparison/stat questions that explicitly name multiple wiki
    pages. Each named page's Introduction/stat chunk (preferring the best one
    in retrieval order) is inserted if missing, replacing the weakest
    non-protected, non-required selected chunk. Fused anchors and page/token
    limits are still respected.
    """
    ordered = list(candidates)
    selected = select_contexts(ordered, config=config)
    pages = list(dict.fromkeys(page for page in named_pages if page))
    if not pages:
        return selected

    order_index = {
        _candidate_key(candidate): index
        for index, candidate in enumerate(ordered)
    }
    protected_keys = {
        _candidate_key(candidate)
        for candidate in ordered[: max(0, config.preserve_fused_top_n)]
    }

    required: list[Candidate] = []
    required_keys: set[str] = set()
    for page in pages:
        page_candidates = [
            candidate for candidate in ordered if candidate.page_title == page
        ]
        if not page_candidates:
            continue
        intro_candidates = [
            candidate
            for candidate in page_candidates
            if _is_intro_or_stat_chunk(candidate)
        ]
        representative = (intro_candidates or page_candidates)[0]
        key = _candidate_key(representative)
        if key not in required_keys:
            required_keys.add(key)
            required.append(representative)

    if not required:
        return selected

    def _rank(candidate: Candidate) -> int:
        return order_index.get(_candidate_key(candidate), len(ordered))

    def _used_tokens(items: Sequence[Candidate]) -> int:
        return sum(candidate.token_count for candidate in items)

    for chunk in required:
        chunk_key = _candidate_key(chunk)
        if any(_candidate_key(candidate) == chunk_key for candidate in selected):
            continue

        # Replace at most one chunk to keep the context count stable. If the
        # replacement is larger than the victim, drop additional weakest chunks
        # until the token budget fits. Restore the original selection if even
        # dropping everything removable cannot fit the required chunk.
        before = list(selected)
        inserted = False
        for _ in range(len(selected) + 1):
            removable = [
                candidate
                for candidate in selected
                if _candidate_key(candidate) not in required_keys
                and _candidate_key(candidate) not in protected_keys
            ]
            if not removable:
                removable = [
                    candidate
                    for candidate in selected
                    if _candidate_key(candidate) not in required_keys
                ]
            if not removable:
                break

            same_page = [
                candidate
                for candidate in removable
                if candidate.page_title == chunk.page_title
            ]
            page_count = sum(
                1 for candidate in selected if candidate.page_title == chunk.page_title
            )
            if page_count >= config.max_chunks_per_page:
                pool = same_page
                if not pool:
                    break
            else:
                pool = removable

            victim = max(pool, key=_rank)
            selected.remove(victim)
            fits = (
                len(selected) < config.max_context_chunks
                and _used_tokens(selected) + chunk.token_count
                <= config.max_context_tokens
            )
            if fits:
                selected.append(chunk)
                inserted = True
                break
        if not inserted:
            selected = before

    selected.sort(key=_rank)
    return selected


def strip_chunk_header(candidate: Candidate) -> str:
    """Remove the leading ``[Page: ... | Section: ...]`` header from chunk text."""
    prefix = f"[Page: {candidate.page_title} | Section: {candidate.section_title}]"
    if candidate.text.startswith(prefix):
        return candidate.text[len(prefix) :].lstrip()
    return candidate.text


def format_contexts(candidates: Sequence[Candidate]) -> list[str]:
    """Render selected chunks as ``[Source n] Page — Section`` blocks (1-based)."""
    blocks = []
    for index, candidate in enumerate(candidates, start=1):
        body = strip_chunk_header(candidate)
        blocks.append(
            f"[Source {index}] {candidate.page_title} — {candidate.section_title}\n{body}"
        )
    return blocks
