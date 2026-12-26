from terraria_rag.citations import (
    citation_summary,
    extract_citations,
    find_invalid_citations,
    format_sources_markdown,
    normalize_citations,
)
from terraria_rag.config import RetrievalConfig
from terraria_rag.retrieval import (
    Candidate,
    anchor_fused_candidates,
    candidate_from_record,
    collapse_by_page,
    format_contexts,
    fuse_branch_records,
    rerank_candidates,
    rrf_fuse,
    select_contexts,
    select_contexts_with_named_pages,
    strip_chunk_header,
)


def make_candidate(row_id, page="Page", tokens=100, section="Sec", text=None, **kw):
    if text is None:
        text = f"[Page: {page} | Section: {section}] body of chunk {row_id}"
    return Candidate(
        row_id=row_id,
        page_title=page,
        section_title=section,
        text=text,
        token_count=tokens,
        **kw,
    )


# ---------------------------------------------------------------------------
# Retrieval: RRF, cap, budget
# ---------------------------------------------------------------------------


def test_rrf_fuse_orders_by_reciprocal_rank():
    fused = rrf_fuse({"dense": [1, 2, 3], "bm25": [3, 2, 4]}, k=60)
    assert [key for key, _ in fused] == [3, 2, 1, 4]
    scores = dict(fused)
    assert scores[2] == 2 / 62
    assert scores[3] == 1 / 63 + 1 / 61
    assert scores[1] == 1 / 61
    assert scores[4] == 1 / 63


def test_rrf_fuse_does_not_double_count_duplicates_in_one_ranking():
    assert rrf_fuse({"dense": [1, 1, 1]}, k=60) == [(1, 1 / 61)]


def test_rrf_fuse_is_deterministic_on_ties():
    first = rrf_fuse({"a": [1, 2], "b": [2, 1]}, k=60)
    second = rrf_fuse({"a": [1, 2], "b": [2, 1]}, k=60)
    assert first == second
    assert {key for key, _ in first} == {1, 2}


def test_select_contexts_enforces_page_cap_and_budget():
    candidates = [
        make_candidate(0, page="A", tokens=100),
        make_candidate(1, page="A", tokens=100),
        make_candidate(2, page="A", tokens=100),  # third from A: capped
        make_candidate(3, page="B", tokens=100),
        make_candidate(4, page="C", tokens=100),  # would exceed budget
    ]
    config = RetrievalConfig(
        max_context_chunks=5, max_chunks_per_page=2, max_context_tokens=350
    )
    selected = select_contexts(candidates, config)
    assert [c.row_id for c in selected] == [0, 1, 3]


def test_select_contexts_respects_chunk_cap():
    candidates = [make_candidate(i, page=f"P{i}", tokens=10) for i in range(6)]
    config = RetrievalConfig(
        max_context_chunks=3, max_chunks_per_page=2, max_context_tokens=4000
    )
    assert [c.row_id for c in select_contexts(candidates, config)] == [0, 1, 2]


def test_select_contexts_skips_oversized_chunk_and_keeps_looking():
    candidates = [
        make_candidate(0, page="Big", tokens=500),
        make_candidate(1, page="Small", tokens=100),
    ]
    config = RetrievalConfig(
        max_context_chunks=5, max_chunks_per_page=2, max_context_tokens=250
    )
    assert [c.row_id for c in select_contexts(candidates, config)] == [1]


def test_select_contexts_allows_first_chunk_when_budget_is_exact():
    candidates = [make_candidate(0, page="A", tokens=250)]
    config = RetrievalConfig(
        max_context_chunks=5, max_chunks_per_page=2, max_context_tokens=250
    )
    assert [c.row_id for c in select_contexts(candidates, config)] == [0]


def test_select_contexts_with_named_pages_adds_intro_and_drops_weakest():
    candidates = [
        make_candidate(0, page="Influx Waver", section="Crafting", chunk_id="iw-craft"),
        make_candidate(1, page="Terra Blade", section="Crafting", chunk_id="tb-craft"),
        make_candidate(2, page="Guide:PvP", section="Weapons", chunk_id="pvp"),
        make_candidate(3, page="Guide:Lunatic", section="Weapons", chunk_id="lunatic"),
        make_candidate(4, page="1.4.1", section="Balance", chunk_id="patch"),
        make_candidate(5, page="Influx Waver", section="Introduction", chunk_id="iw-intro"),
        make_candidate(6, page="Terra Blade", section="Introduction", chunk_id="tb-intro"),
    ]
    config = RetrievalConfig(
        max_context_chunks=5,
        max_chunks_per_page=2,
        max_context_tokens=4000,
        preserve_fused_top_n=2,
    )
    selected = select_contexts_with_named_pages(
        candidates,
        ["Terra Blade", "Influx Waver"],
        config=config,
    )
    assert [c.chunk_id for c in selected] == [
        "iw-craft",
        "tb-craft",
        "pvp",
        "iw-intro",
        "tb-intro",
    ]


def test_select_contexts_with_named_pages_respects_page_cap_and_budget():
    candidates = [
        make_candidate(0, page="A", section="Crafting", tokens=100, chunk_id="a1"),
        make_candidate(1, page="B", section="Crafting", tokens=100, chunk_id="b1"),
        make_candidate(2, page="C", section="Notes", tokens=400, chunk_id="c1"),
        make_candidate(3, page="A", section="Introduction", tokens=100, chunk_id="a-intro"),
    ]
    config = RetrievalConfig(
        max_context_chunks=2,
        max_chunks_per_page=2,
        max_context_tokens=200,
        preserve_fused_top_n=1,
    )
    selected = select_contexts_with_named_pages(candidates, ["A"], config=config)
    assert [c.chunk_id for c in selected] == ["a1", "a-intro"]
    assert sum(c.token_count for c in selected) <= 200


def test_select_contexts_with_named_pages_keeps_selection_if_required_is_too_big():
    candidates = [
        make_candidate(0, page="A", section="Crafting", tokens=100, chunk_id="a1"),
        make_candidate(1, page="B", section="Notes", tokens=100, chunk_id="b1"),
        make_candidate(2, page="A", section="Introduction", tokens=500, chunk_id="a-intro"),
    ]
    config = RetrievalConfig(
        max_context_chunks=2,
        max_chunks_per_page=2,
        max_context_tokens=200,
    )
    selected = select_contexts_with_named_pages(candidates, ["A"], config=config)
    assert [c.chunk_id for c in selected] == ["a1", "b1"]


def test_strip_chunk_header_and_format_contexts():
    candidates = [
        make_candidate(0, page="Zenith", section="Stats"),
        make_candidate(1, page="Guide:Class setups", section="Mage"),
    ]
    assert strip_chunk_header(candidates[0]) == "body of chunk 0"
    blocks = format_contexts(candidates)
    assert blocks[0] == "[Source 1] Zenith — Stats\nbody of chunk 0"
    assert blocks[1] == "[Source 2] Guide:Class setups — Mage\nbody of chunk 1"


def test_strip_chunk_header_passes_through_unprefixed_text():
    candidate = make_candidate(0, text="plain text without header")
    assert strip_chunk_header(candidate) == "plain text without header"


# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------


def test_extract_citations_dedupes_and_filters_to_passed_range():
    text = "A [1] b [3][1] c [0] [9] [2]"
    assert extract_citations(text, max_index=5) == [1, 3, 2]
    assert extract_citations(text) == [1, 3, 0, 9, 2]


def test_extract_citations_handles_empty_or_missing():
    assert extract_citations("") == []
    assert extract_citations("no markers here") == []


def test_find_invalid_citations_flags_zero_and_out_of_range():
    assert find_invalid_citations("x [1] [0] [7] [7] [3]", 3) == [0, 7]


def test_normalize_citations_orders_by_first_appearance():
    text = "B [3], A [1], B again [3], invalid [9], C [2]."
    normalized, source_indices = normalize_citations(text, max_index=3)
    assert normalized == "B [1], A [2], B again [1], invalid [9], C [3]."
    assert source_indices == (3, 1, 2)


def test_normalize_citations_handles_no_valid_markers():
    normalized, source_indices = normalize_citations("No cites [0] [7].", max_index=3)
    assert normalized == "No cites [0] [7]."
    assert source_indices == ()


def test_format_sources_markdown_numbers_every_context_chunk():
    candidates = [
        make_candidate(0, page="Zenith", section="Stats"),
        make_candidate(1, page="Zenith", section="Crafting"),
        make_candidate(
            2,
            page="Guide:Class setups",
            section="Mage",
            url="https://terraria.wiki.gg/wiki/Guide:Class_setups",
        ),
        make_candidate(3, page="Zenith", section="Zenith"),
        make_candidate(4, page="Cloud in a Bottle", section="Crafting"),
    ]
    markdown = format_sources_markdown(candidates)
    lines = markdown.splitlines()
    assert lines == [
        "- **[1]** [Zenith — Stats](https://terraria.wiki.gg/wiki/Zenith)",
        "- **[2]** [Zenith — Crafting](https://terraria.wiki.gg/wiki/Zenith)",
        "- **[3]** [Guide:Class setups — Mage](https://terraria.wiki.gg/wiki/Guide:Class_setups)",
        "- **[4]** [Zenith](https://terraria.wiki.gg/wiki/Zenith)",
        "- **[5]** [Cloud in a Bottle — Crafting](https://terraria.wiki.gg/wiki/Cloud_in_a_Bottle)",
    ]


def test_format_sources_markdown_always_has_entries_for_cited_indices():
    candidates = [
        make_candidate(0, page="Crystal Ball", section="Crystal Ball"),
        make_candidate(1, page="Crystal Ball", section="Crystal Ball"),
        make_candidate(2, page="Crystal", section="Crystal"),
        make_candidate(3, page="Recipes", section="Crystal Ball"),
        make_candidate(4, page="Cloud in a Bottle", section="Crafting"),
    ]
    lines = format_sources_markdown(candidates).splitlines()
    assert len(lines) == 5
    for index, line in enumerate(lines, start=1):
        assert line.startswith(f"- **[{index}]** ")
    assert "[5]" in lines[4]


def test_citation_summary():
    assert citation_summary(5, [1, 3]) == "Passed: [1..5] | Cited: [1, 3]"
    assert citation_summary(0, []) == "Passed: [] | Cited: []"


# ---------------------------------------------------------------------------
# Hybrid branch fusion, collapse, rerank
# ---------------------------------------------------------------------------


def make_record(chunk_id, page="Page", section="Sec", tokens=100, **kw):
    record = {
        "row_id": kw.pop("row_id", 0),
        "chunk_id": chunk_id,
        "page_title": page,
        "section_title": section,
        "text": f"[Page: {page} | Section: {section}] body of {chunk_id}",
        "token_count": tokens,
        "url": kw.pop("url", ""),
        "chunk_type": kw.pop("chunk_type", "prose"),
    }
    record.update(kw)
    return record


def test_fuse_branch_records_retains_branch_and_fused_ranks():
    dense = [
        make_record("a", page="A"),
        make_record("b", page="B"),
        make_record("a", page="A"),  # duplicate within one branch
    ]
    lexical = [make_record("b", page="B"), make_record("c", page="C")]
    fused = fuse_branch_records(dense, lexical, config=RetrievalConfig(rrf_k=60))
    assert [c.chunk_id for c in fused] == ["b", "a", "c"]
    by_id = {c.chunk_id: c for c in fused}
    assert (by_id["a"].dense_rank, by_id["a"].lexical_rank, by_id["a"].fused_rank) == (
        1,
        None,
        2,
    )
    assert (by_id["b"].dense_rank, by_id["b"].lexical_rank, by_id["b"].fused_rank) == (
        2,
        1,
        1,
    )
    assert (by_id["c"].dense_rank, by_id["c"].lexical_rank, by_id["c"].fused_rank) == (
        None,
        2,
        3,
    )
    assert by_id["b"].source == "rrf"
    assert by_id["b"].score == 1 / 62 + 1 / 61


def test_candidate_from_record_handles_missing_optional_fields():
    candidate = candidate_from_record({"chunk_id": "x", "page_title": "P"})
    assert candidate.chunk_id == "x"
    assert candidate.row_id == 0
    assert candidate.token_count == 0
    assert candidate.chunk_type == "prose"


def test_collapse_by_page_keeps_order_and_page_quota():
    candidates = [
        make_candidate(0, page="A"),
        make_candidate(1, page="A"),
        make_candidate(2, page="A"),
        make_candidate(3, page="B"),
        make_candidate(4, page="B"),
        make_candidate(5, page="B"),
    ]
    kept = collapse_by_page(candidates, max_per_page=2)
    assert [c.row_id for c in kept] == [0, 1, 3, 4]


def test_rerank_candidates_sorts_descending_and_breaks_ties_deterministically():
    first = Candidate(
        row_id=0,
        page_title="A",
        section_title="S",
        text="t",
        token_count=1,
        chunk_id="a",
        fused_rank=2,
    )
    second = Candidate(
        row_id=1,
        page_title="B",
        section_title="S",
        text="t",
        token_count=1,
        chunk_id="b",
        fused_rank=1,
    )
    third = Candidate(
        row_id=2,
        page_title="C",
        section_title="S",
        text="t",
        token_count=1,
        chunk_id="c",
        fused_rank=3,
    )
    reranked = rerank_candidates([first, second, third], [0.5, 0.9, 0.5])
    assert [c.chunk_id for c in reranked] == ["b", "a", "c"]
    assert [c.rerank_rank for c in reranked] == [1, 2, 3]
    assert reranked[0].rerank_score == 0.9
    assert reranked[0].source == "rerank"


def test_anchor_fused_candidates_keeps_top_fused_hits_first():
    fused = [make_candidate(0, page="A"), make_candidate(1, page="B")]
    reranked = [
        Candidate(
            row_id=2,
            page_title="C",
            section_title="S",
            text="t",
            token_count=1,
            chunk_id="c",
            source="rerank",
        ),
        Candidate(
            row_id=1,
            page_title="B",
            section_title="S",
            text="t",
            token_count=1,
            chunk_id="",
            source="rerank",
        ),
    ]
    # Candidate row_id=1 is protected by key row:1, so its reranked duplicate is dropped.
    ordered = anchor_fused_candidates(fused, reranked, top_n=2)
    assert [c.page_title for c in ordered] == ["A", "B", "C"]
    assert anchor_fused_candidates(fused, reranked, top_n=0) == reranked


def test_rerank_candidates_validates_score_count():
    candidate = make_candidate(0)
    try:
        rerank_candidates([candidate], [0.1, 0.2])
    except ValueError as exc:
        assert "same length" in str(exc)
    else:
        raise AssertionError("expected ValueError")
