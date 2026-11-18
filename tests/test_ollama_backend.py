from rag.ollama_backend import OllamaChat, OllamaEmbedder


class FakeClient:
    def __init__(self, capabilities: list[str]) -> None:
        self.capabilities = capabilities
        self.chat_kwargs: dict = {}
        self.embed_batches: list[list[str]] = []

    def show(self, model: str) -> dict:
        return {"capabilities": self.capabilities}

    def chat(self, **kwargs):
        self.chat_kwargs = kwargs
        if not kwargs["stream"]:
            return {"message": {"content": " Hello "}, "eval_count": 20, "eval_duration": 2_000_000_000}
        return iter([{"message": {"content": "Hel"}}, {"message": {"content": ""}}, {"message": {"content": "lo"}}])

    def embed(self, model: str, input: list[str]) -> dict:
        self.embed_batches.append(input)
        return {"embeddings": [[1.0, 0.0] for _ in input]}


def test_thinking_is_disabled_for_reasoning_models():
    client = FakeClient(["completion", "thinking"])
    chat = OllamaChat(client, "qwen3:4b", max_new_tokens=10, context_window=2048)
    assert "".join(chat.stream([{"role": "user", "content": "hi"}])) == "Hello"
    assert client.chat_kwargs["think"] is False
    assert client.chat_kwargs["options"]["temperature"] == 0


def test_think_flag_is_not_sent_to_other_models():
    client = FakeClient(["completion"])
    chat = OllamaChat(client, "qwen2.5:7b", max_new_tokens=10, context_window=2048)
    list(chat.stream([{"role": "user", "content": "hi"}]))
    assert "think" not in client.chat_kwargs


def test_complete_returns_text_and_speed():
    chat = OllamaChat(FakeClient([]), "qwen2.5:7b", max_new_tokens=10, context_window=2048)
    assert chat.complete([{"role": "user", "content": "hi"}]) == ("Hello", 10.0)


def test_embedder_batches_requests():
    client = FakeClient([])
    vectors = OllamaEmbedder(client, "bge-m3").embed([f"metin {i}" for i in range(70)])
    assert vectors.shape == (70, 2)
    assert [len(batch) for batch in client.embed_batches] == [32, 32, 6]
