from terraria_rag.prompts import (
    SYSTEM_PROMPT,
    build_messages,
    build_user_prompt,
    out_of_scope_abstention,
)


def test_user_prompt_contains_sources_and_question():
    prompt = build_user_prompt(
        "How do I summon wof?",
        ["[Source 1] Wall of Flesh — Summoning\nThrow the doll."],
    )
    assert "[Source 1] Wall of Flesh — Summoning" in prompt
    assert "Question: How do I summon wof?" in prompt
    assert "Scope note" not in prompt


def test_user_prompt_handles_empty_context_and_scope_note():
    prompt = build_user_prompt(
        "How do you craft the Tizona?",
        [],
        scope_note='"Tizona" redirects to "Legacy:Tizona", outside the corpus.',
    )
    assert "(No sources were retrieved.)" in prompt
    assert "Scope note:" in prompt
    assert "Tizona" in prompt


def test_build_messages_has_system_and_user_roles():
    messages = build_messages("Question?", ["[Source 1] Page — Sec\nText."])
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert "Question?" in messages[1]["content"]
    assert "false premise" in SYSTEM_PROMPT.lower()
    assert "Never invent citations" in SYSTEM_PROMPT
    assert "Scope note" in SYSTEM_PROMPT
    assert "Answer only what the question asks" in SYSTEM_PROMPT
    assert "current Desktop values" in SYSTEM_PROMPT


def test_out_of_scope_abstention_is_deterministic():
    assert out_of_scope_abstention([]) is None
    message = out_of_scope_abstention(["Legacy:Tizona"])
    assert "Legacy:Tizona" in message
    assert "cannot answer" in message.lower()
