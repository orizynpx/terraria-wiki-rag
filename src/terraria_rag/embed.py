"""Qwen3-Embedding wrapper with lazy model loading."""

from __future__ import annotations

from collections.abc import Sequence

from .config import (
    EMBEDDING_MAX_LENGTH,
    EMBEDDING_MODEL_ID,
    EMBEDDING_MODEL_REVISION,
    QUERY_INSTRUCTION,
)


def format_query_for_embedding(
    query: str,
    instruction: str = QUERY_INSTRUCTION,
) -> str:
    """Apply the Qwen3 instruction format on the query side only."""
    return f"Instruct: {instruction}\nQuery: {query}"


class Qwen3Embedder:
    """Lazy SentenceTransformer wrapper with normalized query/doc embeddings."""

    def __init__(
        self,
        model_id: str = EMBEDDING_MODEL_ID,
        *,
        revision: str = EMBEDDING_MODEL_REVISION,
        instruction: str = QUERY_INSTRUCTION,
        batch_size: int = 32,
        max_length: int = EMBEDDING_MAX_LENGTH,
        device: str | None = None,
        model=None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.instruction = instruction
        self.batch_size = batch_size
        self.max_length = max_length
        if model is not None:
            self._model = model
        else:
            from sentence_transformers import SentenceTransformer

            kwargs: dict = {"device": device}
            if revision and revision != "main":
                kwargs["revision"] = revision
            self._model = SentenceTransformer(model_id, **kwargs)
        if hasattr(self._model, "max_seq_length"):
            self._model.max_seq_length = max_length

    def _encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ):
        return self._model.encode(
            list(texts),
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        show_progress_bar: bool = True,
    ):
        """Encode document chunks without an instruction prefix."""
        return self._encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )

    def encode_query(self, query: str):
        """Encode one question with the configured Qwen3 instruction prefix."""
        vectors = self._encode(
            [format_query_for_embedding(query, self.instruction)],
            batch_size=1,
            show_progress_bar=False,
        )
        return vectors[0]
