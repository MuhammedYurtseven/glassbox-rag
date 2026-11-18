"""The RAG use cases the web app exposes: manage the document library, ask questions."""

import threading
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.decomposition import PCA

from rag.chunking import Chunk, chunk_pages
from rag.config import Settings
from rag.documents import MIN_PAGE_CHARS, SUPPORTED_SUFFIXES, Page, clean_pages, read_document
from rag.prompts import build_plain_messages, build_rag_messages
from rag.rerank import Reranker, looks_english
from rag.retrieval import Hit, Retriever

Event = dict[str, Any]


def elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


class ChatModel(Protocol):
    model: str

    def stream(self, messages: list[dict[str, str]], stats: dict | None = None) -> Iterator[str]: ...


class MapProjection:
    """Projects chunk vectors to 2D for the embedding map.

    Refitted whenever the library changes. PCA axes have an arbitrary sign, so each new fit is
    flipped to agree with the previous one; otherwise adding a single document could mirror the map.
    """

    def __init__(self) -> None:
        self._pca: PCA | None = None

    def refit(self, vectors: np.ndarray | None) -> None:
        if vectors is None or len(vectors) < 3:
            self._pca = None
            return
        previous = self._pca
        pca = PCA(n_components=2, random_state=0).fit(vectors)
        if previous is not None:
            for axis in range(2):
                if np.dot(pca.components_[axis], previous.components_[axis]) < 0:
                    pca.components_[axis] *= -1
        self._pca = pca

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        if self._pca is None:
            return np.zeros((len(vectors), 2))
        return self._pca.transform(vectors)


class RagService:
    def __init__(
        self, settings: Settings, retriever: Retriever, chat: ChatModel, reranker: Reranker | None = None
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._chat = chat
        self._reranker = reranker
        self._projection = MapProjection()
        self._sample_sources: set[str] = set()
        self._details: dict[str, dict[str, float]] = {}  # per document: size in bytes, time it was added
        self._lock = threading.Lock()  # library changes are serialized; questions run in parallel

    # ------------------------------------------------------------ library

    def add_files(self, paths: Sequence[Path]) -> Event:
        """Adds documents; a document with the same name as an existing one replaces it."""
        added, skipped = [], []
        for path in paths:
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                skipped.append({"source": path.name, "reason": "unsupported file type"})
                continue
            chunks = self._chunk(clean_pages(read_document(path)))
            if not chunks:
                skipped.append({"source": path.name, "reason": "no readable text (scanned PDF?)"})
                continue
            self._replace(path.name, chunks, size=path.stat().st_size)
            added.append({"source": path.name, "chunks": len(chunks)})
        return self._library_changed(added, skipped)

    def add_text(self, name: str, text: str) -> Event:
        name = Path(name.strip() or "note.txt").name
        chunks = self._chunk(clean_pages([Page(name, 1, text)]))
        if not chunks:
            if text.strip():
                raise ValueError(f"The text is too short to index (at least {MIN_PAGE_CHARS} characters).")
            raise ValueError("There is no text to add.")
        self._replace(name, chunks, size=len(text.encode("utf-8")))
        return self._library_changed([{"source": name, "chunks": len(chunks)}], [])

    def load_samples(self) -> Event:
        paths = sorted(p for p in self._settings.samples_dir.iterdir() if p.suffix.lower() in SUPPORTED_SUFFIXES)
        result = self.add_files(paths)
        self._sample_sources |= {item["source"] for item in result["added"]}
        result["status"] = self.status()
        return result

    def remove(self, source: str) -> Event:
        with self._lock:
            if not self._retriever.remove_sources({source}):
                raise ValueError(f"{source} is not in the library.")
            self._sample_sources.discard(source)
            self._details.pop(source, None)
            self._projection.refit(self._retriever.vectors)
        return {"removed": source, "status": self.status()}

    def clear(self) -> Event:
        with self._lock:
            self._retriever.remove_sources({c.source for c in self._retriever.chunks})
            self._sample_sources.clear()
            self._details.clear()
            self._projection.refit(None)
        return self.status()

    def _replace(self, source: str, chunks: list[Chunk], size: int) -> None:
        with self._lock:
            self._retriever.remove_sources({source})
            self._sample_sources.discard(source)
            self._retriever.add(chunks)
            self._details[source] = {"size": size, "added_at": time.time()}

    def _library_changed(self, added: list[Event], skipped: list[Event]) -> Event:
        with self._lock:
            self._projection.refit(self._retriever.vectors)
        return {"added": added, "skipped": skipped, "status": self.status()}

    def _chunk(self, pages: list[Page]) -> list[Chunk]:
        return chunk_pages(pages, self._settings.chunk_size, self._settings.chunk_overlap)

    # ------------------------------------------------------------ asking

    def ask(self, question: str, compare: bool = True) -> Iterator[Event]:
        """Streams every stage of the pipeline as it happens, so the UI can show how the answer was made:

        embedding → candidates (vector search) → reranked → sources → prompt → rag (answer) → plain → done
        """
        if not len(self._retriever):
            raise ValueError("Add some documents first, then ask about them.")
        top_k = self._settings.top_k

        # 1. Embed the question
        started = time.perf_counter()
        query = self._retriever.embed_query(question)
        embed_ms = elapsed_ms(started)
        yield {
            "type": "embedding",
            "model": self._settings.embed_model,
            "dimensions": int(query.shape[0]),
            "preview": [round(float(v), 3) for v in query[:6]],
            "ms": embed_ms,
        }

        # 2. Vector search: a wide net of candidates
        started = time.perf_counter()
        candidates = self._retriever.search_vector(query, max(self._settings.candidates, top_k))
        search_ms = elapsed_ms(started)
        yield {
            "type": "candidates",
            "searched": len(self._retriever),
            "ms": search_ms,
            "hits": [
                {
                    "rank": r,
                    "position": h.position,
                    "source": h.chunk.source,
                    "page": h.chunk.page,
                    "score": round(h.score, 3),
                    "text": h.chunk.text,
                }
                for r, h in enumerate(candidates, start=1)
            ],
        }

        # 3. Rerank: the cross-encoder reads question and candidate together and re-orders the list.
        # An English-only reranker would score other languages close to zero and could push the right
        # chunk out, so for those questions the (multilingual) vector order is kept.
        started = time.perf_counter()
        skipped = None
        if self._reranker is not None and self._reranker.english_only:
            english_chunks = sum(looks_english(h.chunk.text[:400]) for h in candidates)
            if not looks_english(question):
                skipped = "The reranker only understands English, so the vector-search order is kept for this question."
            elif english_chunks < len(candidates) / 2:
                skipped = "The reranker only understands English and most candidates are in another language, so the vector-search order is kept."
        if self._reranker is not None and candidates and not skipped:
            relevance = self._reranker.score(question, [h.chunk.text for h in candidates])
            order = sorted(range(len(candidates)), key=lambda i: relevance[i], reverse=True)
        else:
            relevance = [None] * len(candidates)
            order = list(range(len(candidates)))
        rerank_ms = elapsed_ms(started)
        yield {
            "type": "reranked",
            "model": self._reranker.model if self._reranker else None,
            "skipped": skipped,
            "ms": rerank_ms,
            "kept": min(top_k, len(order)),
            "ranking": [
                {
                    "rank": new_rank,
                    "vector_rank": i + 1,
                    "position": candidates[i].position,  # the text was already sent with the candidates
                    "source": candidates[i].chunk.source,
                    "page": candidates[i].chunk.page,
                    "cosine": round(candidates[i].score, 3),
                    "relevance": None if relevance[i] is None else round(relevance[i], 3),
                }
                for new_rank, i in enumerate(order, start=1)
            ],
        }

        kept = order[:top_k]
        hits = [candidates[i] for i in kept]
        yield {
            "type": "sources",
            "search_ms": embed_ms + search_ms + rerank_ms,
            "hits": [
                {
                    **self._hit_payload(rank, candidates[i]),
                    "vector_rank": i + 1,
                    "relevance": None if relevance[i] is None else round(relevance[i], 3),
                }
                for rank, i in enumerate(kept, start=1)
            ],
            "query_point": self._point(query),
        }

        # 4. Build the prompt that actually goes to the model
        messages = build_rag_messages(question, hits)
        characters = sum(len(m["content"]) for m in messages)
        yield {
            "type": "prompt",
            "chunks": len(hits),
            "characters": characters,
            "approx_tokens": round(characters / 4),  # rough rule of thumb for English text
            "messages": messages,
        }

        # 5. Generate. The grounded answer comes first: it is the main reply in the chat
        stats: dict = {}
        started = time.perf_counter()
        first_token_s = None
        for piece in self._chat.stream(messages, stats):
            if first_token_s is None:
                first_token_s = round(time.perf_counter() - started, 2)
            yield {"type": "rag", "delta": piece}
        timings: dict[str, Any] = {
            "rag_s": round(time.perf_counter() - started, 1),
            "first_token_s": first_token_s,
            "model": self._chat.model,
            **stats,
        }

        if compare:
            started = time.perf_counter()
            for piece in self._chat.stream(build_plain_messages(question)):
                yield {"type": "plain", "delta": piece}
            timings["plain_s"] = round(time.perf_counter() - started, 1)

        yield {"type": "done", **timings}

    # ------------------------------------------------------------ read models

    def status(self) -> Event:
        chunks = self._retriever.chunks
        per_source = Counter(c.source for c in chunks)
        pages = {source: len({c.page for c in chunks if c.source == source}) for source in per_source}
        return {
            "course": self._settings.course_name,
            "chat_model": self._chat.model,
            "embed_model": self._settings.embed_model,
            "top_k": self._settings.top_k,
            "candidates": self._settings.candidates,
            "rerank_model": self._reranker.model if self._reranker else None,
            "chunk_size": self._settings.chunk_size,
            "chunks": len(chunks),
            "samples_available": self._settings.samples_dir.is_dir(),
            "documents": [
                {
                    "source": s,
                    "chunks": n,
                    "pages": pages[s],
                    "sample": s in self._sample_sources,
                    "size": int(self._details.get(s, {}).get("size", 0)),
                    "added_at": self._details.get(s, {}).get("added_at", 0.0),
                }
                for s, n in per_source.items()
            ],
        }

    def map_points(self) -> list[Event]:
        vectors = self._retriever.vectors
        if vectors is None:
            return []
        points = self._projection.transform(vectors)
        return [
            {"x": round(float(x), 4), "y": round(float(y), 4), "source": c.source, "page": c.page, "preview": c.text[:160]}
            for (x, y), c in zip(points, self._retriever.chunks)
        ]

    def _point(self, vector: np.ndarray) -> dict[str, float]:
        x, y = self._projection.transform(vector[np.newaxis, :])[0]
        return {"x": round(float(x), 4), "y": round(float(y), 4)}

    @staticmethod
    def _hit_payload(rank: int, hit: Hit) -> Event:
        return {
            "rank": rank,
            "position": hit.position,
            "source": hit.chunk.source,
            "page": hit.chunk.page,
            "score": round(hit.score, 3),
            "text": hit.chunk.text,
        }
