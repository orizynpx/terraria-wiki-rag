from terraria_rag.rerank import Qwen3Reranker
from terraria_rag.retrieval import Candidate


class FakeCrossEncoder:
    def __init__(self):
        self.calls = []

    def predict(self, pairs, batch_size=8, show_progress_bar=False):
        self.calls.append((pairs, batch_size, show_progress_bar))
        return [float(len(document)) for _, document in pairs]


def make_candidate(chunk_id, text, fused_rank):
    return Candidate(
        row_id=fused_rank,
        page_title=chunk_id,
        section_title="Sec",
        text=text,
        token_count=1,
        chunk_id=chunk_id,
        fused_rank=fused_rank,
    )


def test_reranker_scores_documents_with_fake_model():
    model = FakeCrossEncoder()
    reranker = Qwen3Reranker(model=model, batch_size=4)
    scores = reranker.score("question", ["a", "abcd"])
    assert scores == [1.0, 4.0]
    assert model.calls[0][1] == 4
    assert model.calls[0][2] is False


def test_reranker_returns_empty_for_no_documents():
    model = FakeCrossEncoder()
    reranker = Qwen3Reranker(model=model)
    assert reranker.score("question", []) == []
    assert model.calls == []


def test_reranker_rerank_orders_candidates_by_length_score():
    model = FakeCrossEncoder()
    reranker = Qwen3Reranker(model=model)
    candidates = [
        make_candidate("short", "a", 1),
        make_candidate("long", "abcdef", 2),
    ]
    ranked = reranker.rerank("question", candidates)
    assert [candidate.chunk_id for candidate in ranked] == ["long", "short"]
    assert ranked[0].rerank_rank == 1
