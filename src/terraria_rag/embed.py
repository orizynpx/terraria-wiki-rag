"""Qwen3-Embedding wrapper and resumable checkpointed document embedding."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from .config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DIM,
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
        batch_size: int = EMBEDDING_BATCH_SIZE,
        max_length: int = EMBEDDING_MAX_LENGTH,
        dtype: str | None = "auto",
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
            import torch
            from sentence_transformers import SentenceTransformer

            kwargs: dict = {"device": device}
            if revision and revision != "main":
                kwargs["revision"] = revision
            if dtype == "auto":
                if torch.cuda.is_available():
                    kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
            elif dtype:
                kwargs["model_kwargs"] = {"torch_dtype": getattr(torch, dtype)}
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


def _write_progress(path: Path, payload: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def embed_with_checkpoints(
    embedder,
    texts: Sequence[str],
    token_counts: Sequence[int],
    *,
    vectors_path: str | Path,
    progress_path: str | Path,
    dim: int = EMBEDDING_DIM,
    batch_size: int = EMBEDDING_BATCH_SIZE,
    fingerprint: str = "",
    sync_callback: Callable[[int, int], None] | None = None,
    sync_every_seconds: float = 120.0,
    show_progress: bool = True,
):
    """Embed texts in length-sorted batches with resumable progress checkpoints.

    Vectors are written into a ``.npy`` memmap at their original row indices.
    Progress is saved after every batch; ``sync_callback(encoded, total)`` is
    called after the first batch, periodically, and at completion (used to copy
    local checkpoints to Drive).  If the process dies, rerunning resumes from
    the last completed batch.
    """
    import numpy as np
    from tqdm.auto import tqdm

    vectors_file = Path(vectors_path)
    progress_file = Path(progress_path)
    vectors_file.parent.mkdir(parents=True, exist_ok=True)
    progress_file.parent.mkdir(parents=True, exist_ok=True)

    total = len(texts)
    if len(token_counts) != total:
        raise ValueError("texts and token_counts must have the same length")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    progress: dict = {}
    if progress_file.exists():
        try:
            progress = json.loads(progress_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            progress = {}

    can_resume = (
        bool(progress)
        and progress.get("total") == total
        and progress.get("dim", dim) == dim
        and progress.get("fingerprint", "") == fingerprint
        and vectors_file.exists()
    )
    if can_resume:
        encoded = int(progress.get("encoded", 0))
        if not (0 <= encoded <= total):
            can_resume = False
            encoded = 0
    else:
        encoded = 0

    order = np.argsort(np.asarray(token_counts, dtype=np.int64), kind="stable")
    memmap = np.lib.format.open_memmap(
        vectors_file,
        mode="r+" if can_resume else "w+",
        dtype=np.float32,
        shape=(total, dim),
    )
    if can_resume and memmap.shape != (total, dim):
        del memmap
        memmap = np.lib.format.open_memmap(
            vectors_file, mode="w+", dtype=np.float32, shape=(total, dim)
        )
        encoded = 0

    initial_encoded = encoded
    started = time.monotonic()
    last_sync = started
    last_synced = encoded
    bar = (
        tqdm(total=total, initial=encoded, desc="Embedding chunks", unit="chunk")
        if show_progress
        else None
    )
    try:
        while encoded < total:
            end = min(encoded + batch_size, total)
            indices = order[encoded:end]
            batch_texts = [texts[int(index)] for index in indices]
            batch_vectors = embedder.encode_documents(
                batch_texts,
                batch_size=batch_size,
                show_progress_bar=False,
            )
            array = np.asarray(batch_vectors, dtype=np.float32)
            if array.ndim != 2 or array.shape != (len(indices), dim):
                raise ValueError(
                    f"embedding batch shape mismatch: expected {(len(indices), dim)}, "
                    f"got {array.shape}"
                )
            memmap[indices] = array
            memmap.flush()
            encoded = end
            elapsed = max(time.monotonic() - started, 1e-6)
            rate = (encoded - initial_encoded) / elapsed
            _write_progress(
                progress_file,
                {
                    "encoded": encoded,
                    "total": total,
                    "dim": dim,
                    "fingerprint": fingerprint,
                    "batch_size": batch_size,
                    "elapsed_seconds": round(elapsed, 1),
                    "chunks_per_second": round(rate, 2),
                },
            )
            if bar is not None:
                bar.update(len(indices))
                bar.set_postfix({"chunks/s": round(rate, 1)})
            now = time.monotonic()
            if sync_callback is not None and (
                last_synced == initial_encoded or now - last_sync >= sync_every_seconds
            ):
                sync_callback(encoded, total)
                last_sync = now
                last_synced = encoded
        if sync_callback is not None and last_synced != encoded:
            sync_callback(encoded, total)
    finally:
        if bar is not None:
            bar.close()
    return memmap
