"""End-to-end hybrid retrieval pipeline with full rank provenance."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .aliases import AliasRecord, QueryExpansion, expand_query
from .config import RETRIEVAL, RetrievalConfig
from .index import search_dense, search_lexical
from .retrieval import (
    Candidate,
    collapse_by_page,
    format_contexts,
    fuse_branch_records,
    select_contexts,
)


@dataclass(frozen=True)
class RetrievalTrace:
    question: str
    expansion: QueryExpansion
    dense_records: tuple[Mapping, ...]
    lexical_records: tuple[Mapping, ...]
    fused: tuple[Candidate, ...]
    pool: tuple[Candidate, ...]
    reranked: tuple[Candidate, ...]
    selected: tuple[Candidate, ...]
    contexts: tuple[str, ...]


def retrieve(
    table,
    question: str,
    *,
    embedder,
    reranker,
    alias_records: Sequence[AliasRecord] = (),
    config: RetrievalConfig = RETRIEVAL,
    where: str | None = None,
) -> RetrievalTrace:
    """Run filtered dense + BM25 retrieval, RRF, rerank, and context selection."""
    expansion = expand_query(question, alias_records)
    query_vector = embedder.encode_query(question)

    dense_records = tuple(
        search_dense(
            table,
            query_vector,
            limit=config.dense_top_k,
            where=where,
        )
    )
    lexical_records = tuple(
        search_lexical(
            table,
            expansion.lexical_query,
            limit=config.lexical_top_k,
            where=where,
        )
    )
    fused = tuple(fuse_branch_records(dense_records, lexical_records, config=config))
    pool = tuple(
        collapse_by_page(
            fused,
            max_per_page=config.max_chunks_per_page,
        )[: config.rerank_candidates]
    )
    reranked = tuple(reranker.rerank(question, pool)) if pool else ()
    selected = tuple(select_contexts(reranked, config=config))
    contexts = tuple(format_contexts(selected))
    return RetrievalTrace(
        question=question,
        expansion=expansion,
        dense_records=dense_records,
        lexical_records=lexical_records,
        fused=fused,
        pool=pool,
        reranked=reranked,
        selected=selected,
        contexts=contexts,
    )


def scope_note_for_expansion(expansion: QueryExpansion) -> str | None:
    """Return a prompt hint when the query maps to out-of-scope wiki content."""
    if not expansion.out_of_scope_targets:
        return None
    targets = ", ".join(f'"{target}"' for target in expansion.out_of_scope_targets)
    return (
        f"Part of the question maps to wiki content outside the indexed corpus: {targets}."
    )


def candidate_to_dict(candidate: Candidate) -> dict:
    """Serialize the ranking provenance fields useful in debug logs."""
    return {
        "chunk_id": candidate.chunk_id,
        "page_title": candidate.page_title,
        "section_title": candidate.section_title,
        "chunk_type": candidate.chunk_type,
        "token_count": candidate.token_count,
        "dense_rank": candidate.dense_rank,
        "lexical_rank": candidate.lexical_rank,
        "fused_rank": candidate.fused_rank,
        "rerank_score": candidate.rerank_score,
        "rerank_rank": candidate.rerank_rank,
    }


def trace_to_debug_dict(trace: RetrievalTrace, *, include_pool: bool = True) -> dict:
    """Serialize a retrieval trace for JSON logs without chunk text blobs."""
    data = {
        "question": trace.question,
        "lexical_query": trace.expansion.lexical_query,
        "canonical_titles": list(trace.expansion.canonical_titles),
        "out_of_scope_targets": list(trace.expansion.out_of_scope_targets),
        "dense_pages": [str(r.get("page_title", "")) for r in trace.dense_records],
        "lexical_pages": [str(r.get("page_title", "")) for r in trace.lexical_records],
        "fused": [candidate_to_dict(candidate) for candidate in trace.fused],
        "reranked": [candidate_to_dict(candidate) for candidate in trace.reranked],
        "selected": [candidate_to_dict(candidate) for candidate in trace.selected],
        "contexts": list(trace.contexts),
    }
    if include_pool:
        data["pool"] = [candidate_to_dict(candidate) for candidate in trace.pool]
    return data
