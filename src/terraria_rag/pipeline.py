"""End-to-end hybrid retrieval pipeline with full rank provenance."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .aliases import AliasRecord, QueryExpansion, expand_query
from .config import RETRIEVAL, RetrievalConfig
from .index import search_dense, search_lexical
from .retrieval import (
    Candidate,
    anchor_fused_candidates,
    format_contexts,
    fuse_branch_records,
    select_contexts,
    select_contexts_with_named_pages,
)

_COMPARISON_CUE_RE = re.compile(
    r"\b(?:higher|lower|more|less|greater|smaller|better|worse|"
    r"compare|compared|versus|vs\.?|than)\b",
    re.IGNORECASE,
)
_STAT_CUE_RE = re.compile(
    r"\b(?:damage|defense|defence|health|mana|speed|knockback|critical|"
    r"use time|drop rate|value|price|stats?|statistics)\b",
    re.IGNORECASE,
)


def required_named_pages(
    question: str,
    canonical_titles: Sequence[str],
) -> tuple[str, ...]:
    """Return explicitly named pages needing stat-chunk coverage.

    Only comparison/stat questions that match at least two canonical pages
    trigger the extra coverage rule, so summoning/crafting questions keep
    their normal reranked context selection.
    """
    titles = tuple(dict.fromkeys(title for title in canonical_titles if title))
    if len(titles) < 2:
        return ()
    if not (_COMPARISON_CUE_RE.search(question) and _STAT_CUE_RE.search(question)):
        return ()
    return titles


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
    # A resolved alias (for example eol -> Empress of Light) helps dense
    # retrieval as well as lexical search.
    query_vector = embedder.encode_query(expansion.lexical_query)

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
    # Do not cap per page before reranking: an item's stat/infobox chunk can
    # rank just below another section of the same page and would be dropped.
    # The per-page cap is still enforced by ``select_contexts`` after rerank.
    pool = fused[: config.rerank_candidates]
    reranked = tuple(reranker.rerank(question, pool)) if pool else ()
    selection_order = anchor_fused_candidates(
        fused,
        reranked,
        top_n=config.preserve_fused_top_n,
    )
    named_pages = required_named_pages(question, expansion.canonical_titles)
    if named_pages:
        selected = tuple(
            select_contexts_with_named_pages(
                selection_order,
                named_pages,
                config=config,
            )
        )
    else:
        selected = tuple(select_contexts(selection_order, config=config))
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
        f"The question maps to wiki content outside the indexed corpus: {targets}. "
        "Treat this as an out-of-scope request: abstain and state that it is "
        "outside the indexed Terraria Official Wiki corpus. Do not reconstruct "
        "an answer from incidental mentions in other sources."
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
