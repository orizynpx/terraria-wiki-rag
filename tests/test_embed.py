from terraria_rag.embed import Qwen3Embedder, format_query_for_embedding


class FakeEmbeddingModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return [[1.0, 0.0] for _ in texts]


def test_format_query_for_embedding_uses_instruction_prefix():
    assert (
        format_query_for_embedding("What is Zenith?", "Find Terraria wiki passages")
        == "Instruct: Find Terraria wiki passages\nQuery: What is Zenith?"
    )


def test_embedder_documents_and_query_are_normalized():
    model = FakeEmbeddingModel()
    model.max_seq_length = 32768
    embedder = Qwen3Embedder(
        model=model,
        instruction="Find Terraria passages",
        max_length=1024,
    )
    assert model.max_seq_length == 1024
    docs = embedder.encode_documents(["doc a", "doc b"], batch_size=2, show_progress_bar=False)
    assert docs == [[1.0, 0.0], [1.0, 0.0]]
    texts, kwargs = model.calls[0]
    assert texts == ["doc a", "doc b"]
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["batch_size"] == 2
    assert kwargs["show_progress_bar"] is False

    query_vec = embedder.encode_query("How do I summon wof?")
    assert query_vec == [1.0, 0.0]
    query_text = model.calls[1][0][0]
    assert query_text == "Instruct: Find Terraria passages\nQuery: How do I summon wof?"
