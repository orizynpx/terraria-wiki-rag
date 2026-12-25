"""Grounded prompt construction for the local generator."""

from __future__ import annotations

from collections.abc import Sequence

SYSTEM_PROMPT = """You are a Terraria Official Wiki assistant. Answer the question using ONLY the provided [Source n] passages.

Rules:
- Cite every factual claim with [n] using the source number, for example [1].
- Only cite source numbers that actually support the claim. Never invent citations or cite a source that was not provided.
- Answer only what the question asks. Do not add unrequested version history, patch notes, lore, or tangential details.
- Prefer current Desktop values when sources mention multiple versions. Mention another version only if the question asks about that version or if it is needed to correct a false premise.
- If the question contains a false premise, explicitly correct the premise using the sources and cite the correction.
- If the sources do not contain enough information, or the question is outside the indexed Terraria Official Wiki corpus, say that you cannot answer from the provided sources. Do not use outside knowledge.
- If a Scope note says the question maps to content outside the indexed corpus, abstain and state that it is out of scope. Do not reconstruct an answer from incidental mentions of the term in the sources.
- Keep the answer concise. Do not append a sources list; the application renders source links separately."""


def build_user_prompt(
    question: str,
    contexts: Sequence[str],
    *,
    scope_note: str | None = None,
) -> str:
    """Insert retrieved context blocks and the question into the user turn."""
    source_text = "\n\n".join(contexts) if contexts else "(No sources were retrieved.)"
    sections: list[str] = []
    if scope_note:
        sections.append(f"Scope note: {scope_note}")
    sections.append(f"Sources:\n{source_text}")
    sections.append(
        f"Question: {question}\n\n"
        "Answer using only the sources above and cite factual claims as [n]."
    )
    return "\n\n".join(sections)


def build_messages(
    question: str,
    contexts: Sequence[str],
    *,
    scope_note: str | None = None,
) -> list[dict[str, str]]:
    """Return a chat-completion message list for the generator."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_prompt(question, contexts, scope_note=scope_note),
        },
    ]


def out_of_scope_abstention(targets: Sequence[str]) -> str | None:
    """Deterministic abstention when a query term redirects out of scope.

    Small local generators may still reconstruct an answer from incidental
    mentions of an excluded term elsewhere in the corpus; this guard ensures
    legacy/Old-gen-only requests abstain consistently.
    """
    if not targets:
        return None
    target_list = ", ".join(f'"{target}"' for target in targets)
    return (
        f"The requested subject maps to out-of-scope wiki content ({target_list}), "
        "which is excluded from the indexed Terraria Official Wiki corpus. "
        "I cannot answer this question from the available sources."
    )
