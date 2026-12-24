from terraria_rag.evaluation import (
    first_relevant_rank,
    hit_at_k,
    mean_reciprocal_rank,
    reciprocal_rank,
    records_page_rank,
)


def test_first_relevant_rank_returns_one_based_rank_or_none():
    pages = ["A", "B", "C"]
    assert first_relevant_rank(pages, ["B", "C"]) == 2
    assert first_relevant_rank(pages, ["D"]) is None
    assert first_relevant_rank(pages, []) is None


def test_records_page_rank_reads_page_title_field():
    records = [{"page_title": "A"}, {"page_title": "Zenith"}]
    assert records_page_rank(records, ["Zenith"]) == 2


def test_hit_at_k_and_mrr_helpers():
    assert hit_at_k(1, 20)
    assert hit_at_k(20, 20)
    assert not hit_at_k(21, 20)
    assert not hit_at_k(None, 20)
    assert reciprocal_rank(4) == 0.25
    assert reciprocal_rank(None) == 0.0
    assert mean_reciprocal_rank([1, 2, None]) == (1 + 0.5) / 3
    assert mean_reciprocal_rank([]) == 0.0
