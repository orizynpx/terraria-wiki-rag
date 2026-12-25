"""Gradio chat UI helpers for the grounded Terraria RAG assistant."""

from __future__ import annotations

from collections.abc import Sequence

from .assistant import AnswerResult, RagAssistant

GRADIO_VERSION = "6.30.0"

DEFAULT_EXAMPLES = (
    "What is the maximum health a player can reach in Terraria?",
    "How do you craft the Night's Edge?",
    "How do I summon wof?",
)


def format_chat_answer(result: AnswerResult) -> str:
    """Render one assistant answer with citation warnings and sources."""
    parts = [result.answer.strip()]
    if result.invalid_citations:
        parts.append(
            f"> Warning: invalid citations ignored: {list(result.invalid_citations)}"
        )
    if result.sources_markdown.strip():
        parts.append(f"---\n**Sources**\n\n{result.sources_markdown.strip()}")
    return "\n\n".join(part for part in parts if part)


def chat_reply(assistant: RagAssistant, message: str) -> str:
    """Answer one independent question; chat history is never passed to the model."""
    question = (message or "").strip()
    if not question:
        return ""
    try:
        return format_chat_answer(assistant.answer(question))
    except Exception as exc:  # noqa: BLE001 - keep the chat UI responsive
        return f"Error while answering: {type(exc).__name__}: {exc}"


def resolve_share(runtime: str, share: bool | None) -> bool:
    """Resolve whether to create a public Gradio share link."""
    if share is not None:
        return bool(share)
    return runtime == "kaggle"


def build_chat_demo(
    assistant: RagAssistant,
    *,
    examples: Sequence[str] | None = None,
):
    """Build a Gradio ChatInterface backed by one persistent assistant."""
    import gradio as gr

    example_list = list(DEFAULT_EXAMPLES if examples is None else examples)

    def reply(message, history):
        # Accept Gradio's history argument but never pass it to retrieval/generation.
        _ = history
        return chat_reply(assistant, message)

    return gr.ChatInterface(
        fn=reply,
        examples=example_list,
        title="Terraria Wiki RAG",
        description=(
            "Ask independent questions about the Terraria Official Wiki "
            "(mainspace + Guide pages). Answers include citations and sources. "
            "Follow-up questions are treated as new questions."
        ),
        concurrency_limit=1,
        flagging_mode="never",
        save_history=False,
        analytics_enabled=False,
        show_progress="minimal",
    )


def launch_chat_demo(
    demo,
    *,
    runtime: str = "local",
    share: bool | None = None,
):
    """Launch the Gradio demo with runtime-aware sharing and inline display."""
    share_link = resolve_share(runtime, share)
    inline = runtime != "kaggle"
    demo.queue(default_concurrency_limit=1)
    return demo.launch(
        share=share_link,
        inline=inline,
        debug=False,
        inbrowser=False,
    )
