from terraria_rag.evaluation import summarize_retrieval_results


def test_summarize_retrieval_results_splits_tiers_and_excludes_unanswerable():
    rows = [
        {
            "difficulty": "easy",
            "answerable": True,
            "dense_rank": 1,
            "lexical_rank": 3,
            "fused_rank": 2,
            "rerank_rank": 1,
            "context_rank": 1,
        },
        {
            "difficulty": "hard",
            "answerable": True,
            "dense_rank": None,
            "lexical_rank": 25,
            "fused_rank": 21,
            "rerank_rank": None,
            "context_rank": None,
        },
        {
            "difficulty": "hard",
            "answerable": False,
            "dense_rank": 1,
            "lexical_rank": 1,
            "fused_rank": 1,
            "rerank_rank": 1,
            "context_rank": 1,
        },
    ]
    summary = summarize_retrieval_results(rows, recall_k=20)
    assert summary["all"]["n"] == 2
    assert summary["all"]["dense_hit@20"] == 0.5
    assert summary["all"]["lexical_hit@20"] == 0.5
    assert summary["all"]["fused_hit@20"] == 0.5
    assert summary["easy"]["context_hit"] == 1.0
    assert summary["hard"]["context_hit"] == 0.0
    assert summary["hard"]["context_mrr"] == 0.0
