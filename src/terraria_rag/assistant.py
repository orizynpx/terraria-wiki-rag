"""Shared grounded answer pipeline and interactive Q&A loop."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .citations import (
    find_invalid_citations,
    format_sources_markdown,
    normalize_citations,
)
from .config import RETRIEVAL, RetrievalConfig
from .pipeline import RetrievalTrace, retrieve, scope_note_for_expansion
from .prompts import build_messages, out_of_scope_abstention


@dataclass(frozen=True)
class GeneratedAnswer:
    answer: str
    citations: tuple[int, ...]
    invalid_citations: tuple[int, ...]
    abstained: bool
    source_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class AnswerResult:
    question: str
    answer: str
    citations: tuple[int, ...]
    invalid_citations: tuple[int, ...]
    abstained: bool
    sources_markdown: str
    contexts: tuple[str, ...]
    out_of_scope_targets: tuple[str, ...]
    trace: RetrievalTrace | None = None


def generate_grounded_answer(
    question: str,
    contexts: Sequence[str],
    *,
    generator,
    scope_note: str | None = None,
    out_of_scope_targets: Sequence[str] = (),
) -> GeneratedAnswer:
    """Generate and validate one grounded answer with deterministic abstention."""
    abstention = out_of_scope_abstention(out_of_scope_targets)
    if abstention is not None:
        return GeneratedAnswer(
            answer=abstention,
            citations=(),
            invalid_citations=(),
            abstained=True,
        )

    messages = build_messages(question, contexts, scope_note=scope_note)
    raw_answer = generator.generate(messages)
    answer, source_indices = normalize_citations(raw_answer, max_index=len(contexts))
    invalid = tuple(find_invalid_citations(raw_answer, max_index=len(contexts)))
    return GeneratedAnswer(
        answer=answer,
        citations=tuple(range(1, len(source_indices) + 1)),
        invalid_citations=invalid,
        abstained=False,
        source_indices=source_indices,
    )


class RagAssistant:
    """Stateful wrapper holding retrieval/generation components for chat."""

    def __init__(
        self,
        *,
        table,
        embedder,
        reranker,
        generator,
        alias_records=(),
        config: RetrievalConfig = RETRIEVAL,
        where: str | None = None,
    ) -> None:
        self.table = table
        self.embedder = embedder
        self.reranker = reranker
        self.generator = generator
        self.alias_records = tuple(alias_records)
        self.config = config
        self.where = where

    def retrieve(self, question: str) -> RetrievalTrace:
        return retrieve(
            self.table,
            question,
            embedder=self.embedder,
            reranker=self.reranker,
            alias_records=self.alias_records,
            config=self.config,
            where=self.where,
        )

    def answer(self, question: str) -> AnswerResult:
        trace = self.retrieve(question)
        generated = generate_grounded_answer(
            question,
            trace.contexts,
            generator=self.generator,
            scope_note=scope_note_for_expansion(trace.expansion),
            out_of_scope_targets=trace.expansion.out_of_scope_targets,
        )
        cited_selected = tuple(
            trace.selected[index - 1]
            for index in generated.source_indices
            if 1 <= index <= len(trace.selected)
        )
        return AnswerResult(
            question=question,
            answer=generated.answer,
            citations=generated.citations,
            invalid_citations=generated.invalid_citations,
            abstained=generated.abstained,
            sources_markdown=format_sources_markdown(cited_selected),
            contexts=tuple(trace.contexts),
            out_of_scope_targets=tuple(trace.expansion.out_of_scope_targets),
            trace=trace,
        )


def run_chat_loop(
    assistant,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    """Interactive independent-question loop; exits on quit/exit/EOF."""
    output_fn("Terraria Wiki RAG — type a question, or 'quit'/'exit' to stop.")
    while True:
        try:
            question = input_fn("\nQuestion: ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\nStopped.")
            return
        question = (question or "").strip()
        if not question:
            continue
        if question.casefold() in {"quit", "exit"}:
            output_fn("Goodbye.")
            return
        try:
            result = assistant.answer(question)
        except Exception as exc:  # noqa: BLE001 - keep interactive shell alive
            output_fn(f"Error while answering: {type(exc).__name__}: {exc}")
            continue
        output_fn(f"\nAssistant:\n{result.answer}")
        if result.invalid_citations:
            output_fn(f"Invalid citations: {list(result.invalid_citations)}")
        if result.sources_markdown:
            output_fn(f"\nSources:\n{result.sources_markdown}")
