import hashlib
import re
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import Settings  # noqa: E402
from rag.retrieval import Retriever  # noqa: E402
from rag.service import RagService  # noqa: E402

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


class FakeEmbedder:
    """Bag-of-words hashed into a small vector: texts sharing words end up close together."""

    dim = 256

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
                rows[row, bucket] += 1.0
        return rows


class FakeChat:
    model = "fake-model"

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def stream(self, messages: list[dict[str, str]], stats: dict | None = None) -> Iterator[str]:
        self.calls.append(messages)
        yield "Answer "
        yield "[1]"
        if stats is not None:
            stats.update(prompt_tokens=120, output_tokens=2, tokens_per_s=50.0)


class FakeReranker:
    """Prefers passages that mention a chosen keyword, so tests know the expected order."""

    model = "fake-cross-encoder"

    def __init__(self, keyword: str = "", english_only: bool = False) -> None:
        self.keyword = keyword
        self.english_only = english_only
        self.calls = 0

    def score(self, question: str, passages) -> list[float]:
        self.calls += 1
        return [0.9 if self.keyword and self.keyword in p.lower() else 0.1 for p in passages]


@pytest.fixture
def settings() -> Settings:
    return Settings(course_name="Test Course", samples_dir=SAMPLES_DIR, chunk_size=600, top_k=3, candidates=8)


@pytest.fixture
def chat() -> FakeChat:
    return FakeChat()


@pytest.fixture
def reranker() -> FakeReranker:
    return FakeReranker()


@pytest.fixture
def service(settings: Settings, chat: FakeChat, reranker: FakeReranker) -> RagService:
    rag = RagService(settings, Retriever(FakeEmbedder()), chat, reranker)
    rag.load_samples()
    return rag
