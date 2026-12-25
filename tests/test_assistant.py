from types import SimpleNamespace

from terraria_rag.aliases import QueryExpansion
from terraria_rag.assistant import (
    RagAssistant,
    generate_grounded_answer,
    run_chat_loop,
)
from terraria_rag.retrieval import Candidate


class FakeGenerator:
    def __init__(self, answer="Answer [1]"):
        self.answer = answer
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)
        return self.answer


def test_generate_grounded_answer_extracts_and_validates_citations():
    generator = FakeGenerator("Grounded fact [1], bogus [7].")
    result = generate_grounded_answer(
        "Question?",
        ["[Source 1] Page — Sec\nText."],
        generator=generator,
    )
    assert not result.abstained
    assert result.citations == (1,)
    assert result.invalid_citations == (7,)
    assert generator.calls[0][0]["role"] == "system"


def test_generate_grounded_answer_renumbers_citations_in_appearance_order():
    generator = FakeGenerator("First [2], second [5], again [2], third [1].")
    result = generate_grounded_answer(
        "Question?",
        [f"[Source {i}] Page {i} — Sec\nText." for i in range(1, 6)],
        generator=generator,
    )
    assert result.answer == "First [1], second [2], again [1], third [3]."
    assert result.citations == (1, 2, 3)
    assert result.source_indices == (2, 5, 1)
    assert result.invalid_citations == ()


def test_generate_grounded_answer_abstains_without_calling_generator():
    generator = FakeGenerator()
    result = generate_grounded_answer(
        "How do you craft the Tizona?",
        ["[Source 1] Page — Sec\nMentions Tizona."],
        generator=generator,
        out_of_scope_targets=["Legacy:Tizona"],
    )
    assert result.abstained
    assert "Legacy:Tizona" in result.answer
    assert result.citations == ()
    assert generator.calls == []


def test_rag_assistant_combines_retrieval_generation_and_sources(monkeypatch):
    selected = (
        Candidate(
            row_id=0,
            page_title="Zenith",
            section_title="Stats",
            text="[Page: Zenith | Section: Stats] 190 damage",
            token_count=5,
            url="https://terraria.wiki.gg/wiki/Zenith",
        ),
    )
    fake_trace = SimpleNamespace(
        expansion=QueryExpansion("What is Zenith?", ("Zenith",), ()),
        contexts=("[Source 1] Zenith — Stats\n190 damage",),
        selected=selected,
    )
    monkeypatch.setattr("terraria_rag.assistant.retrieve", lambda *a, **k: fake_trace)
    assistant = RagAssistant(
        table=object(),
        embedder=object(),
        reranker=object(),
        generator=FakeGenerator("190 damage [1]"),
    )
    result = assistant.answer("What is Zenith?")
    assert result.answer == "190 damage [1]"
    assert result.citations == (1,)
    assert "https://terraria.wiki.gg/wiki/Zenith" in result.sources_markdown
    assert "**[1]**" in result.sources_markdown
    assert result.trace is fake_trace


def test_rag_assistant_lists_only_cited_sources_in_citation_order(monkeypatch):
    selected = tuple(
        Candidate(
            row_id=index,
            page_title=page,
            section_title="Sec",
            text=f"[Page: {page} | Section: Sec] text",
            token_count=5,
            url=f"https://terraria.wiki.gg/wiki/{page}",
        )
        for index, page in enumerate(["One", "Two", "Three"], start=1)
    )
    fake_trace = SimpleNamespace(
        expansion=QueryExpansion("Q?", (), ()),
        contexts=tuple(f"[Source {i}] Page — Sec\ntext" for i in range(1, 4)),
        selected=selected,
    )
    monkeypatch.setattr("terraria_rag.assistant.retrieve", lambda *a, **k: fake_trace)
    assistant = RagAssistant(
        table=object(),
        embedder=object(),
        reranker=object(),
        generator=FakeGenerator("From Three [3], then One [1], again Three [3]."),
    )
    result = assistant.answer("Q?")
    assert result.answer == "From Three [1], then One [2], again Three [1]."
    assert result.citations == (1, 2)
    lines = result.sources_markdown.splitlines()
    assert len(lines) == 2
    assert "**[1]**" in lines[0] and "Three" in lines[0]
    assert "**[2]**" in lines[1] and "One" in lines[1]
    assert "Two" not in result.sources_markdown


def test_rag_assistant_has_no_sources_when_answer_has_no_citations(monkeypatch):
    selected = (
        Candidate(
            row_id=0,
            page_title="Zenith",
            section_title="Stats",
            text="[Page: Zenith | Section: Stats] 190 damage",
            token_count=5,
            url="https://terraria.wiki.gg/wiki/Zenith",
        ),
    )
    fake_trace = SimpleNamespace(
        expansion=QueryExpansion("Q?", (), ()),
        contexts=("[Source 1] Zenith — Stats\n190 damage",),
        selected=selected,
    )
    monkeypatch.setattr("terraria_rag.assistant.retrieve", lambda *a, **k: fake_trace)
    assistant = RagAssistant(
        table=object(),
        embedder=object(),
        reranker=object(),
        generator=FakeGenerator("No citations here."),
    )
    result = assistant.answer("Q?")
    assert result.citations == ()
    assert result.sources_markdown == ""


def test_run_chat_loop_handles_questions_errors_and_quit():
    inputs = iter(["What is Zenith?", "bad question", "quit"])
    outputs = []

    class FakeAssistant:
        def answer(self, question):
            if "bad" in question:
                raise RuntimeError("boom")
            return SimpleNamespace(
                answer="190 damage [1]",
                invalid_citations=(),
                sources_markdown="- [Zenith](https://example.test)",
            )

    run_chat_loop(
        FakeAssistant(),
        input_fn=lambda prompt: next(inputs),
        output_fn=outputs.append,
    )
    text = "\n".join(outputs)
    assert "190 damage [1]" in text
    assert "Error while answering: RuntimeError: boom" in text
    assert "Sources:" in text
    assert "Goodbye." in text


def test_run_chat_loop_handles_eof():
    outputs = []
    run_chat_loop(
        object(),
        input_fn=lambda prompt: (_ for _ in ()).throw(EOFError()),
        output_fn=outputs.append,
    )
    assert any("Stopped." in line for line in outputs)
