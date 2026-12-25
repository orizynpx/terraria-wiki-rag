import sys
import types

from terraria_rag.assistant import AnswerResult
from terraria_rag.ui import (
    build_chat_demo,
    chat_reply,
    format_chat_answer,
    launch_chat_demo,
    resolve_share,
)


class FakeAssistant:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.questions = []

    def answer(self, question):
        self.questions.append(question)
        if self.error is not None:
            raise self.error
        return self.result


def _result(**overrides):
    values = {
        "question": "Q",
        "answer": "A [1]",
        "citations": (1,),
        "invalid_citations": (),
        "abstained": False,
        "sources_markdown": "[1] Page — https://example/wiki/Page",
        "contexts": ("context",),
        "out_of_scope_targets": (),
    }
    values.update(overrides)
    return AnswerResult(**values)


def test_format_chat_answer_includes_sources():
    text = format_chat_answer(_result())
    assert text.startswith("A [1]")
    assert "**Sources**" in text
    assert "[1] Page" in text


def test_format_chat_answer_warns_about_invalid_citations():
    text = format_chat_answer(_result(invalid_citations=(3,)))
    assert "invalid citations ignored: [3]" in text
    assert "**Sources**" in text


def test_chat_reply_uses_only_current_message_and_ignores_history():
    assistant = FakeAssistant(result=_result())
    assert chat_reply(assistant, "  How do I craft the Ankh Shield?  ") == (
        format_chat_answer(_result())
    )
    assert assistant.questions == ["How do I craft the Ankh Shield?"]


def test_chat_reply_handles_empty_message_and_errors():
    assistant = FakeAssistant(error=RuntimeError("boom"))
    assert chat_reply(assistant, "   ") == ""
    assert assistant.questions == []
    assert chat_reply(assistant, "hello") == "Error while answering: RuntimeError: boom"
    assert assistant.questions == ["hello"]


def test_resolve_share_runtime_defaults_and_overrides():
    assert resolve_share("kaggle", None) is True
    assert resolve_share("colab", None) is False
    assert resolve_share("local", None) is False
    assert resolve_share("kaggle", False) is False
    assert resolve_share("colab", True) is True


def test_build_chat_demo_ignores_history_and_is_single_concurrency(monkeypatch):
    captured = {}

    class FakeChatInterface:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.fn = kwargs["fn"]

    fake_gr = types.ModuleType("gradio")
    fake_gr.ChatInterface = FakeChatInterface
    monkeypatch.setitem(sys.modules, "gradio", fake_gr)

    assistant = FakeAssistant(result=_result())
    demo = build_chat_demo(assistant, examples=["Q1"])
    assert isinstance(demo, FakeChatInterface)
    assert captured["examples"] == ["Q1"]
    assert captured["concurrency_limit"] == 1
    assert captured["flagging_mode"] == "never"
    assert captured["analytics_enabled"] is False

    # History is passed by Gradio but intentionally ignored by the handler.
    reply = demo.fn("Q2", [{"role": "user", "content": "Q1"}])
    assert reply == format_chat_answer(_result())
    assert assistant.questions == ["Q2"]


def test_launch_chat_demo_configures_queue_and_runtime_options():
    calls = {}

    class FakeDemo:
        def queue(self, **kwargs):
            calls["queue"] = kwargs
            return self

        def launch(self, **kwargs):
            calls["launch"] = kwargs
            return "launched"

    demo = FakeDemo()
    assert launch_chat_demo(demo, runtime="kaggle") == "launched"
    assert calls["queue"] == {"default_concurrency_limit": 1}
    assert calls["launch"] == {
        "share": True,
        "inline": False,
        "debug": False,
        "inbrowser": False,
    }

    calls.clear()
    launch_chat_demo(demo, runtime="colab")
    assert calls["launch"]["share"] is False
    assert calls["launch"]["inline"] is True
