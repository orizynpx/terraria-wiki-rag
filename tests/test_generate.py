from terraria_rag.generate import LlamaCppGenerator


class FakeLlama:
    def __init__(self):
        self.calls = []

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": "  grounded answer [1]  "}}]}


def test_generator_calls_chat_completion_with_deterministic_defaults():
    fake = FakeLlama()
    generator = LlamaCppGenerator("unused.gguf", seed=7, llm=fake)
    messages = [{"role": "user", "content": "hello"}]
    answer = generator.generate(messages, max_tokens=64, temperature=0.0, top_p=1.0)
    assert answer == "grounded answer [1]"
    call = fake.calls[0]
    assert call["messages"] == messages
    assert call["max_tokens"] == 64
    assert call["temperature"] == 0.0
    assert call["top_p"] == 1.0
    assert call["seed"] == 7
