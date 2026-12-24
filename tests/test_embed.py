import json

import numpy as np

from terraria_rag.embed import (
    Qwen3Embedder,
    embed_with_checkpoints,
    format_query_for_embedding,
)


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


class FakeBatchEncoder:
    def __init__(self):
        self.calls = []

    def encode_documents(self, texts, batch_size=8, show_progress_bar=False):
        self.calls.append(list(texts))
        return np.asarray([[float(len(text)), float(len(text))] for text in texts])


def test_embed_with_checkpoints_sorts_by_length_and_saves_progress(tmp_path):
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    token_counts = [5, 4, 3, 2, 1]
    vectors_path = tmp_path / "vectors.npy"
    progress_path = tmp_path / "progress.json"
    synced = []
    encoder = FakeBatchEncoder()
    vectors = embed_with_checkpoints(
        encoder,
        texts,
        token_counts,
        vectors_path=vectors_path,
        progress_path=progress_path,
        dim=2,
        batch_size=2,
        fingerprint="fp",
        sync_callback=lambda done, total: synced.append((done, total)),
        sync_every_seconds=0,
        show_progress=False,
    )
    assert encoder.calls == [["eeeee", "dddd"], ["ccc", "bb"], ["a"]]
    assert [row.tolist() for row in vectors] == [
        [1.0, 1.0],
        [2.0, 2.0],
        [3.0, 3.0],
        [4.0, 4.0],
        [5.0, 5.0],
    ]
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    assert progress["encoded"] == 5
    assert progress["total"] == 5
    assert progress["fingerprint"] == "fp"
    assert synced[-1] == (5, 5)
    del vectors


def test_embed_with_checkpoints_resumes_from_saved_progress(tmp_path):
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    token_counts = [5, 4, 3, 2, 1]
    vectors_path = tmp_path / "vectors.npy"
    progress_path = tmp_path / "progress.json"
    # Pretend the two longest chunks (indices 4 and 3) were already embedded.
    np.save(vectors_path, np.zeros((5, 2), dtype=np.float32))
    progress_path.write_text(
        json.dumps(
            {
                "encoded": 2,
                "total": 5,
                "dim": 2,
                "fingerprint": "fp",
                "batch_size": 2,
            }
        ),
        encoding="utf-8",
    )
    encoder = FakeBatchEncoder()
    vectors = embed_with_checkpoints(
        encoder,
        texts,
        token_counts,
        vectors_path=vectors_path,
        progress_path=progress_path,
        dim=2,
        batch_size=2,
        fingerprint="fp",
        show_progress=False,
    )
    assert encoder.calls == [["ccc", "bb"], ["a"]]
    assert vectors[4].tolist() == [0.0, 0.0]
    assert vectors[0].tolist() == [1.0, 1.0]
    assert json.loads(progress_path.read_text(encoding="utf-8"))["encoded"] == 5


def test_embed_with_checkpoints_resets_on_fingerprint_mismatch(tmp_path):
    texts = ["a", "bb"]
    token_counts = [2, 1]
    vectors_path = tmp_path / "vectors.npy"
    progress_path = tmp_path / "progress.json"
    np.save(vectors_path, np.ones((2, 2), dtype=np.float32))
    progress_path.write_text(
        json.dumps(
            {
                "encoded": 2,
                "total": 2,
                "dim": 2,
                "fingerprint": "old",
            }
        ),
        encoding="utf-8",
    )
    encoder = FakeBatchEncoder()
    vectors = embed_with_checkpoints(
        encoder,
        texts,
        token_counts,
        vectors_path=vectors_path,
        progress_path=progress_path,
        dim=2,
        batch_size=2,
        fingerprint="new",
        show_progress=False,
    )
    assert encoder.calls == [["bb", "a"]]
    assert vectors[0].tolist() == [1.0, 1.0]
    assert json.loads(progress_path.read_text(encoding="utf-8"))["fingerprint"] == "new"
