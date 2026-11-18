"""Second-stage ranking with a cross-encoder.

Vector search is fast because the question and every chunk are embedded separately; it is
used to cast a wide net (the top candidates). A cross-encoder reads the question and one
candidate *together*, which is slower but much more precise, so it only re-orders that short list.
"""

import math
from collections.abc import Sequence
from typing import Protocol


class Reranker(Protocol):
    model: str
    english_only: bool

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        """Relevance of each passage to the question, between 0 and 1."""
        ...


# Frequent function words of Turkish (the other language this demo meets); they give away
# a Turkish question even when it is typed without Turkish letters ("kediler ne kadar yasar").
_TURKISH_WORDS = {
    "ne", "nedir", "nasil", "nasıl", "neden", "niye", "hangi", "kim", "kac", "kaç", "mi", "mı", "mu", "mü",
    "ve", "ile", "bir", "bu", "su", "şu", "icin", "için", "gibi", "kadar", "daha", "en", "var", "yok",
}


def looks_english(text: str) -> bool:
    """A cheap check, good enough to decide whether an English-only reranker can be trusted."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    non_ascii = sum(1 for c in letters if not c.isascii())
    if non_ascii / len(letters) > 0.02:
        return False
    words = {w.strip("?.!,;:").lower() for w in text.split()}
    return len(words & _TURKISH_WORDS) < 2


def to_relevance(raw: Sequence[float]) -> list[float]:
    # Depending on the library version the model returns probabilities (0–1) or raw logits;
    # logits are squashed with a sigmoid so the UI always shows a 0–1 relevance.
    values = [float(v) for v in raw]
    if all(0.0 <= v <= 1.0 for v in values):
        return values
    return [1 / (1 + math.exp(-v)) for v in values]


class CrossEncoderReranker:
    def __init__(self, model_id: str) -> None:
        from sentence_transformers import CrossEncoder  # heavy import, only when reranking is enabled

        self.model = model_id
        # The ms-marco cross-encoders were trained on English web search only
        self.english_only = "ms-marco" in model_id.lower()
        # CPU on purpose: the GPU memory is left to the Ollama models
        self._encoder = CrossEncoder(model_id, device="cpu", max_length=512)

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        raw = self._encoder.predict([(question, p) for p in passages], batch_size=32, show_progress_bar=False)
        return to_relevance(raw)
