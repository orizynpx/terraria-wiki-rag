"""Local llama.cpp generator wrapper for Qwen3.5-9B GGUF."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .config import (
    LLM_CTX_SIZE,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    LLM_TOP_P,
)


class LlamaCppGenerator:
    """Lazy wrapper around ``llama_cpp.Llama`` chat completions."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        n_ctx: int = LLM_CTX_SIZE,
        n_gpu_layers: int = -1,
        seed: int = 0,
        verbose: bool = False,
        llm=None,
    ) -> None:
        self.model_path = str(model_path)
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.seed = seed
        if llm is not None:
            self._llm = llm
        else:
            from llama_cpp import Llama

            self._llm = Llama(
                model_path=self.model_path,
                n_ctx=n_ctx,
                n_gpu_layers=n_gpu_layers,
                verbose=verbose,
            )

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = LLM_MAX_TOKENS,
        temperature: float = LLM_TEMPERATURE,
        top_p: float = LLM_TOP_P,
        seed: int | None = None,
    ) -> str:
        """Generate one assistant reply from a chat message list."""
        response = self._llm.create_chat_completion(
            messages=list(messages),
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=self.seed if seed is None else seed,
        )
        content = response["choices"][0]["message"].get("content") or ""
        return content.strip()
