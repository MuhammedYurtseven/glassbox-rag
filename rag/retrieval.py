"""Dense retrieval: chunk vectors in a FAISS index, searched by cosine similarity."""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from rag.chunking import Chunk


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Returns one row per text."""
        ...


@dataclass(frozen=True)
class Hit:
    position: int  # row in the index, also the point on the embedding map
    chunk: Chunk
    score: float   # cosine similarity in [-1, 1]


def embedding_text(chunk: Chunk, with_section: bool = True) -> str:
    """What is embedded for a chunk. The file name ("hafta3_bagli_liste") and the section title
    ("2. LoRA: Low-Rank Adaptation") often name the topic better than the chunk itself, so they
    are embedded with it ("contextual chunk headers"). The chunk text the model reads stays unchanged."""
    parts = [Path(chunk.source).stem.replace("_", " ")]
    if with_section and chunk.section and not chunk.text.startswith(chunk.section):
        parts.append(chunk.section)
    parts.append(chunk.text)
    return "\n".join(parts)


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors / np.maximum(norms, 1e-12))


class Retriever:
    """Keeps chunks, their vectors and the FAISS index in sync. Safe to use from several threads."""

    def __init__(self, embedder: Embedder, with_sections: bool = False) -> None:
        self._embedder = embedder
        self.with_sections = with_sections
        self._lock = threading.RLock()
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None
        self._index: faiss.Index | None = None

    @property
    def chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks)

    @property
    def vectors(self) -> np.ndarray | None:
        with self._lock:
            return self._vectors

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    def embedding_text(self, chunk: Chunk) -> str:
        return embedding_text(chunk, self.with_sections)

    def __len__(self) -> int:
        with self._lock:
            return len(self._chunks)

    def embed_query(self, question: str) -> np.ndarray:
        return normalize_rows(self._embedder.embed([question]))[0]

    def add(self, new_chunks: Sequence[Chunk]) -> None:
        if not new_chunks:
            return
        vectors = normalize_rows(self._embedder.embed([self.embedding_text(c) for c in new_chunks]))
        with self._lock:
            self._vectors = vectors if self._vectors is None else np.vstack([self._vectors, vectors])
            self._chunks.extend(new_chunks)
            self._rebuild_index()

    def remove_sources(self, sources: set[str]) -> int:
        """Drops every chunk of the given documents. Returns how many chunks were removed."""
        with self._lock:
            keep = [i for i, chunk in enumerate(self._chunks) if chunk.source not in sources]
            removed = len(self._chunks) - len(keep)
            if not removed:
                return 0
            self._chunks = [self._chunks[i] for i in keep]
            self._vectors = np.ascontiguousarray(self._vectors[keep]) if keep else None
            self._rebuild_index()
            return removed

    def search(self, question: str, k: int) -> list[Hit]:
        return self.search_vector(self.embed_query(question), k)

    def search_vector(self, query: np.ndarray, k: int) -> list[Hit]:
        with self._lock:
            if self._index is None:
                return []
            k = min(k, len(self._chunks))
            scores, positions = self._index.search(query[np.newaxis, :], k)
            return [Hit(int(p), self._chunks[p], float(s)) for s, p in zip(scores[0], positions[0])]

    def _rebuild_index(self) -> None:
        # Exact search with inner product; on unit vectors this equals cosine similarity.
        # A flat index is instant for a few thousand chunks; the paper's 21M passages needed HNSW.
        if self._vectors is None:
            self._index = None
            return
        index = faiss.IndexFlatIP(self._vectors.shape[1])
        index.add(self._vectors)
        self._index = index
