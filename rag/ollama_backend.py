"""Embedding and chat models served by a local Ollama instance."""

from collections.abc import Iterator, Sequence

import numpy as np
from ollama import Client

EMBED_BATCH_SIZE = 32


class OllamaEmbedder:
    def __init__(self, client: Client, model: str) -> None:
        self._client = client
        self._model = model

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            response = self._client.embed(model=self._model, input=list(texts[start:start + EMBED_BATCH_SIZE]))
            rows.extend(response["embeddings"])
        return np.asarray(rows, dtype="float32")


def supports_thinking(client: Client, model: str) -> bool:
    """Hybrid reasoning models (e.g. qwen3) write a long hidden 'thinking' part before answering."""
    try:
        return "thinking" in (client.show(model).get("capabilities") or [])
    except Exception:
        return False


class OllamaChat:
    def __init__(self, client: Client, model: str, max_new_tokens: int, context_window: int) -> None:
        self._client = client
        self.model = model
        self._options = {
            "temperature": 0,  # deterministic: the same question gives the same answer during the demo
            "num_predict": max_new_tokens,
            "num_ctx": context_window,
        }
        # Thinking is switched off for a live demo: it only adds latency for short, grounded answers
        self._extra = {"think": False} if supports_thinking(client, model) else {}

    def stream(self, messages: list[dict[str, str]], stats: dict | None = None) -> Iterator[str]:
        """Yields the answer piece by piece as the model writes it.

        If `stats` is given, it is filled with the token counts Ollama reports at the end
        (prompt_tokens, output_tokens, tokens_per_s).
        """
        for part in self._client.chat(
            model=self.model, messages=messages, stream=True, options=self._options, keep_alive="30m", **self._extra
        ):
            piece = part["message"]["content"]
            if piece:
                yield piece
            if stats is not None and part.get("done"):
                seconds = max((part.get("eval_duration") or 0) / 1e9, 1e-9)
                stats.update(
                    prompt_tokens=part.get("prompt_eval_count") or 0,
                    output_tokens=part.get("eval_count") or 0,
                    tokens_per_s=round((part.get("eval_count") or 0) / seconds, 1),
                )

    def complete(self, messages: list[dict[str, str]]) -> tuple[str, float]:
        """The whole answer at once, plus generation speed in tokens per second (for measurements)."""
        response = self._client.chat(
            model=self.model, messages=messages, stream=False, options=self._options, keep_alive="30m", **self._extra
        )
        seconds = max(response["eval_duration"] / 1e9, 1e-9)
        return response["message"]["content"].strip(), response["eval_count"] / seconds


def make_client(host: str) -> Client:
    return Client(host=host)
