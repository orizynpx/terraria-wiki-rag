"""Cross-encoder reranker wrapper for Qwen3-Reranker-0.6B."""

from __future__ import annotations

from collections.abc import Sequence

from .config import (
    RERANKER_BATCH_SIZE,
    RERANKER_INSTRUCTION,
    RERANKER_MAX_LENGTH,
    RERANKER_MODEL_ID,
)
from .retrieval import Candidate, rerank_candidates


class Qwen3Reranker:
    """Lazy wrapper around sentence-transformers ``CrossEncoder``."""

    def __init__(
        self,
        model_id: str = RERANKER_MODEL_ID,
        *,
        instruction: str = RERANKER_INSTRUCTION,
        max_length: int = RERANKER_MAX_LENGTH,
        batch_size: int = RERANKER_BATCH_SIZE,
        device: str | None = None,
        model=None,
    ) -> None:
        self.model_id = model_id
        self.instruction = instruction
        self.max_length = max_length
        self.batch_size = batch_size
        if model is not None:
            self._model = model
        else:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                model_id,
                prompts={"retrieval": instruction},
                default_prompt_name="retrieval",
                max_length=max_length,
                device=device,
            )

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return one raw relevance score per document for ``query``."""
        if not documents:
            return []
        pairs = [(query, document) for document in documents]
        scores = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(score) for score in scores]

    def rerank(
        self,
        query: str,
        candidates: Sequence[Candidate],
    ) -> list[Candidate]:
        """Score candidate chunk texts and return them in descending order."""
        scores = self.score(query, [candidate.text for candidate in candidates])
        return rerank_candidates(candidates, scores)
