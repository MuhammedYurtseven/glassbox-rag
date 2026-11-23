"""The RAG use cases the web app exposes: manage the document library, ask questions."""

import re
import threading
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.decomposition import PCA

from rag.chunking import Chunk, chunk_pages, shared_overlap
from rag.config import Settings
from rag.documents import (
    MIN_PAGE_CHARS,
    SUPPORTED_SUFFIXES,
    CleaningReport,
    Page,
    clean_with_report,
    find_text_headings,
    heading_title,
    read_document,
)
from rag.bm25 import BM25
from rag.evaluation import SAMPLE_CASES, TEST_LECTURE_CASES, EvalCase, answer_is_correct, says_not_covered
from rag.prompts import build_plain_messages, build_rag_messages
from rag.rerank import Reranker, looks_english
from rag.retrieval import Hit, Retriever, embedding_text

Event = dict[str, Any]


def elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


LIST_ITEM = re.compile(r"^(?:[-*•‣◦▪]|\d+[.)])\s+")


def document_sections(pages: list[Page]) -> list[Event]:
    """The cleaned text split at its headings. Each section lists its elements in reading order:
    the heading, paragraphs (separated by blank lines) and list items (lines starting with a bullet)."""
    sections: list[Event] = []
    current: Event | None = None
    previous_heading = False
    for page in pages:
        headings = set(page.headings)
        for block in re.split(r"\n\s*\n", page.text):
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            paragraph: list[str] = []
            open_item = False  # the last list item stopped mid-sentence, so the next line continues it

            def flush() -> None:
                if paragraph:
                    current["elements"].append({"kind": "paragraph", "page": page.page, "text": " ".join(paragraph)})
                    paragraph.clear()

            for line in lines:
                if line in headings:
                    if current is not None:
                        flush()
                    if previous_heading and current is not None:
                        current["title"] += " " + heading_title(line)
                        current["elements"][-1]["text"] += " " + heading_title(line)
                    else:
                        current = {"title": heading_title(line), "page": page.page, "elements": []}
                        sections.append(current)
                        current["elements"].append({"kind": "heading", "page": page.page, "text": heading_title(line)})
                    previous_heading = True
                    continue
                previous_heading = False
                if current is None:
                    current = {"title": "", "page": page.page, "elements": []}  # text before the first heading
                    sections.append(current)
                if LIST_ITEM.match(line):
                    flush()
                    current["elements"].append({"kind": "list", "page": page.page, "text": line})
                elif open_item:
                    current["elements"][-1]["text"] += " " + line  # a list item wrapped onto the next line
                else:
                    paragraph.append(line)
                    continue
                open_item = not line.endswith((".", "!", "?", ":", ";"))
            if current is not None:
                flush()
    return sections


def rank_of_answer(hits: Sequence[Hit], case: EvalCase) -> int | None:
    """1-based rank of the first chunk from the expected document (and page, if given)."""
    for rank, hit in enumerate(hits, start=1):
        if hit.chunk.source == case.source and case.page in (None, hit.chunk.page):
            return rank
    return None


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


@dataclass(frozen=True)
class DocumentRecord:
    """What the library keeps about a document besides its chunks: the parsing step, for the pipeline view."""

    raw_pages: list[Page]    # text as extracted from the file
    clean_pages: list[Page]  # after cleaning; pages with too little text are left out
    report: CleaningReport
    size: int                # bytes
    added_at: float          # epoch seconds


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
        self._documents: dict[str, DocumentRecord] = {}
        self._version = 0  # bumped on every library change; keys the cached comparison index
        self._comparison_index: tuple[int, Retriever] | None = None
        self._bm25_index: tuple[int, BM25] | None = None
        self._lock = threading.Lock()  # library changes are serialized; questions run in parallel

    # ------------------------------------------------------------ library

    def add_files(self, paths: Sequence[Path]) -> Event:
        """Adds documents; a document with the same name as an existing one replaces it."""
        added, skipped = [], []
        for path in paths:
            for event in self.index_file(path):
                if event["type"] == "added":
                    added.append({"source": event["source"], "chunks": event["chunks"]})
                elif event["type"] == "skipped":
                    skipped.append({"source": event["source"], "reason": event["reason"]})
        return self._library_changed(added, skipped)

    def add_file_streaming(self, path: Path) -> Iterator[Event]:
        """Like add_files for one file, but reports each Prepare stage the moment it is done,
        then the new library status."""
        added, skipped = [], []
        try:
            for event in self.index_file(path):
                if event["type"] == "added":
                    added.append({"source": event["source"], "chunks": event["chunks"]})
                elif event["type"] == "skipped":
                    skipped.append({"source": event["source"], "reason": event["reason"]})
                else:
                    yield event
        finally:
            # Runs even when the client disconnects mid-way: the document may already be in the index,
            # and the embedding map must be refitted to include it.
            result = self._library_changed(added, skipped)
        yield {"type": "done", **result}

    def index_file(self, path: Path) -> Iterator[Event]:
        """Reads, cleans, chunks and embeds one file, yielding a "stage" event after each step and
        finally "added" or "skipped"."""
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            yield {"type": "skipped", "source": path.name, "reason": "unsupported file type"}
            return

        started = time.perf_counter()
        raw = read_document(path)
        yield {"type": "stage", "stage": "document", "source": path.name, "ms": elapsed_ms(started),
               "pages": len(raw), "size": path.stat().st_size}

        started = time.perf_counter()
        clean, report = clean_with_report(raw)
        yield {"type": "stage", "stage": "parsing", "source": path.name, "ms": elapsed_ms(started),
               "pages_kept": len(clean), "removed_lines": len(report.removed_lines),
               "characters": sum(len(p.text) for p in clean)}

        started = time.perf_counter()
        chunks = self._chunk(clean)
        if not chunks:
            yield {"type": "skipped", "source": path.name, "reason": "no readable text (scanned PDF?)"}
            return
        yield {"type": "stage", "stage": "chunking", "source": path.name, "ms": elapsed_ms(started),
               "chunks": len(chunks)}

        started = time.perf_counter()
        self._replace(path.name, chunks, DocumentRecord(raw, clean, report, path.stat().st_size, time.time()))
        vectors = self._retriever.vectors
        yield {"type": "stage", "stage": "embeddings", "source": path.name, "ms": elapsed_ms(started),
               "vectors": len(chunks), "dimensions": int(vectors.shape[1]) if vectors is not None else 0}
        yield {"type": "added", "source": path.name, "chunks": len(chunks)}

    def add_text(self, name: str, text: str) -> Event:
        name = Path(name.strip() or "note.txt").name
        raw = [Page(name, 1, text, find_text_headings(text))]
        clean, report = clean_with_report(raw)
        chunks = self._chunk(clean)
        if not chunks:
            if text.strip():
                raise ValueError(f"The text is too short to index (at least {MIN_PAGE_CHARS} characters).")
            raise ValueError("There is no text to add.")
        self._replace(name, chunks, DocumentRecord(raw, clean, report, len(text.encode("utf-8")), time.time()))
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
            self._documents.pop(source, None)
            self._version += 1
            self._projection.refit(self._retriever.vectors)
        return {"removed": source, "status": self.status()}

    def clear(self) -> Event:
        with self._lock:
            self._retriever.remove_sources({c.source for c in self._retriever.chunks})
            self._sample_sources.clear()
            self._documents.clear()
            self._version += 1
            self._projection.refit(None)
        return self.status()

    def _replace(self, source: str, chunks: list[Chunk], record: DocumentRecord) -> None:
        with self._lock:
            self._retriever.remove_sources({source})
            self._sample_sources.discard(source)
            self._retriever.add(chunks)
            self._documents[source] = record
            self._version += 1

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
        candidates = self._retriever.search_vector(query, self._candidate_count)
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
                    "section": h.chunk.section,
                    "score": round(h.score, 3),
                    "text": h.chunk.text,
                }
                for r, h in enumerate(candidates, start=1)
            ],
        }

        # 3. Rerank: the cross-encoder reads question and candidate together and re-orders the list
        started = time.perf_counter()
        relevance, order, skipped = self._rerank(question, candidates)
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

    def retrieve(self, question: str) -> list[Hit]:
        """The chunks the model would read for this question: vector search, then rerank, top k."""
        candidates = self._retriever.search(question, self._candidate_count)
        _, order, _ = self._rerank(question, candidates)
        return [candidates[i] for i in order[: self._settings.top_k]]

    @property
    def _candidate_count(self) -> int:
        return max(self._settings.candidates, self._settings.top_k)

    def _rerank(self, question: str, candidates: list[Hit]) -> tuple[list[float | None], list[int], str | None]:
        """Relevance per candidate, the new order (candidate indices) and why reranking was skipped, if it was.

        An English-only reranker would score other languages close to zero and could push the right
        chunk out, so for those questions the (multilingual) vector order is kept.
        """
        skipped = None
        if self._reranker is not None and self._reranker.english_only:
            english_chunks = sum(looks_english(h.chunk.text[:400]) for h in candidates)
            if not looks_english(question):
                skipped = "The reranker only understands English, so the vector-search order is kept for this question."
            elif english_chunks < len(candidates) / 2:
                skipped = "The reranker only understands English and most candidates are in another language, so the vector-search order is kept."
        if self._reranker is None or not candidates or skipped:
            return [None] * len(candidates), list(range(len(candidates))), skipped
        relevance = self._reranker.score(question, [h.chunk.text for h in candidates])
        return relevance, sorted(range(len(candidates)), key=lambda i: relevance[i], reverse=True), None

    # ------------------------------------------------------------ evaluation

    def suggested_cases(self) -> list[Event]:
        """Built-in test questions for the documents in the library right now. Questions the documents
        do not cover come with each set, so the answer check also tests saying "not covered"."""
        present = set(self._documents)
        cases = []
        for group in (SAMPLE_CASES, TEST_LECTURE_CASES):
            if any(case.source in present for case in group):
                cases.extend(
                    {"question": c.question, "source": c.source, "page": c.page, "answer": c.answer}
                    for c in group if c.source is None or c.source in present
                )
        return cases

    K_VALUES = (1, 3, 5, 10, 20)

    def evaluate(self, cases: Sequence[EvalCase]) -> Event:
        """Retrieval quality on test questions whose answer location is known: where does the right
        chunk rank with keyword search (BM25), with vector search, and after reranking?
        Hit@1 = ranked first; Hit@k = among the chunks the model reads; the curve shows Hit@k for
        several k, like the paper's experiment with the number of retrieved documents (Figure 3)."""
        if not len(self._retriever):
            raise ValueError("Add some documents first, then evaluate retrieval on them.")
        if any(not case.question.strip() for case in cases):
            raise ValueError("Every test question needs some text.")
        located = [case for case in cases if case.source]
        if not located:
            raise ValueError("Add at least one test question and the document that answers it.")
        unknown = sorted({c.source for c in located} - set(self._documents))
        if unknown:
            raise ValueError(f"Not in the knowledge base: {', '.join(unknown)}.")

        top_k = self._settings.top_k
        started = time.perf_counter()
        other = self._comparison_index_now()
        bm25 = self._bm25_now()
        chunks = self._retriever.chunks
        results = []
        for case in located:
            candidates = self._retriever.search(case.question, self._candidate_count)
            _, order, skipped = self._rerank(case.question, candidates)
            reranked = [candidates[i] for i in order]
            keyword = [Hit(i, chunks[i], 0.0) for i in bm25.search(case.question, self._candidate_count)]
            results.append({
                "question": case.question,
                "source": case.source,
                "page": case.page,
                "bm25_rank": rank_of_answer(keyword, case),
                "comparison_rank": rank_of_answer(other.search(case.question, self._candidate_count), case) if other else None,
                "vector_rank": rank_of_answer(candidates, case),
                "rerank_rank": rank_of_answer(reranked, case),
                "skipped": skipped,
                "found": {"source": reranked[0].chunk.source, "page": reranked[0].chunk.page} if reranked else None,
            })

        def hit_at(key: str, k: int) -> float:
            return round(sum(r[key] is not None and r[key] <= k for r in results) / len(results), 3)

        def summary(key: str) -> Event:
            return {"hit_1": hit_at(key, 1), "hit_k": hit_at(key, top_k)}

        ks = [k for k in self.K_VALUES if k <= self._candidate_count]
        return {
            "cases": len(results),
            "top_k": top_k,
            "candidates": self._candidate_count,
            "rerank_model": self._reranker.model if self._reranker else None,
            "ms": elapsed_ms(started),
            "section_titles": self._retriever.with_sections,
            # The same search on an index built the other way (with section titles if they are off,
            # without if they are on). None when no section heading was found: nothing to compare.
            "comparison": {"section_titles": not self._retriever.with_sections, **summary("comparison_rank")} if other else None,
            "bm25": summary("bm25_rank"),
            "vector": summary("vector_rank"),
            "rerank": summary("rerank_rank"),
            "curve": {
                "k": ks,
                "bm25": [hit_at("bm25_rank", k) for k in ks],
                "vector": [hit_at("vector_rank", k) for k in ks],
                "rerank": [hit_at("rerank_rank", k) for k in ks],
            },
            "results": results,
        }

    def evaluate_answers(self, cases: Sequence[EvalCase]) -> Iterator[Event]:
        """Answer quality: the full pipeline answers each question, and the answer is checked.
        Correct = it contains the expected answer, or, for a question the documents do not cover,
        it says so instead of guessing. One event per question, so the UI can show progress."""
        if not len(self._retriever):
            raise ValueError("Add some documents first, then check answers about them.")
        checkable = [c for c in cases if c.question.strip() and (c.answer or c.source is None)]
        if not checkable:
            raise ValueError("Give at least one question an expected answer, or add one the documents do not cover.")
        correct = {"covered": 0, "uncovered": 0}
        totals = {"covered": 0, "uncovered": 0}
        started = time.perf_counter()
        for index, case in enumerate(checkable):
            asked = time.perf_counter()
            hits = self.retrieve(case.question)
            answer = "".join(self._chat.stream(build_rag_messages(case.question, hits))).strip()
            ok = answer_is_correct(case, answer)
            kind = "uncovered" if case.source is None else "covered"
            totals[kind] += 1
            correct[kind] += ok
            yield {
                "type": "answer",
                "index": index,
                "total": len(checkable),
                "question": case.question,
                "expected": case.answer if case.source else None,  # None: "not covered" is expected
                "answer": answer,
                "said_not_covered": says_not_covered(answer),
                "correct": ok,
                "ms": elapsed_ms(asked),
            }
        yield {
            "type": "done",
            "cases": len(checkable),
            "correct": correct["covered"] + correct["uncovered"],
            "covered": {"cases": totals["covered"], "correct": correct["covered"]},
            "uncovered": {"cases": totals["uncovered"], "correct": correct["uncovered"]},
            "model": self._chat.model,
            "ms": elapsed_ms(started),
        }

    def _bm25_now(self) -> BM25:
        """A keyword index over the same chunks (file name + text, like the vectors), kept until the library changes."""
        if self._bm25_index is None or self._bm25_index[0] != self._version:
            texts = [embedding_text(c, with_section=False) for c in self._retriever.chunks]
            self._bm25_index = (self._version, BM25(texts))
        return self._bm25_index[1]

    def _comparison_index_now(self) -> Retriever | None:
        """The same chunks embedded the other way (section titles on <-> off), to measure what the
        titles change. Built on demand and kept until the library changes."""
        chunks = self._retriever.chunks
        if not any(c.section for c in chunks):
            return None
        if self._comparison_index is None or self._comparison_index[0] != self._version:
            other = Retriever(self._retriever.embedder, with_sections=not self._retriever.with_sections)
            other.add(chunks)
            self._comparison_index = (self._version, other)
        return self._comparison_index[1]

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
                    "size": self._documents[s].size if s in self._documents else 0,
                    "added_at": self._documents[s].added_at if s in self._documents else 0.0,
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

    # ------------------------------------------------------------ pipeline view: one stage at a time

    def document_pages(self, source: str) -> Event:
        """Parsing: the text of every page as extracted, and after cleaning."""
        record = self._record(source)
        clean = {p.page: p.text for p in record.clean_pages}
        chunks_per_page = Counter(c.page for c in self._retriever.chunks if c.source == source)
        return {
            "source": source,
            "pages": [
                {
                    "page": p.page,
                    "raw": p.text,
                    "clean": clean.get(p.page, ""),
                    "kept": p.page in clean,
                    "chunks": chunks_per_page[p.page],
                }
                for p in record.raw_pages
            ],
            "sections": document_sections(record.clean_pages),
            "removed_lines": [{"text": r.text, "key": r.key, "pages": r.pages} for r in record.report.removed_lines],
            "dropped_pages": [page for _, page in record.report.dropped_pages],
            "raw_chars": sum(len(p.text) for p in record.raw_pages),
            "clean_chars": sum(len(p.text) for p in record.clean_pages),
            "min_page_chars": MIN_PAGE_CHARS,
        }

    def document_chunks(self, source: str) -> Event:
        """Chunking: the chunks of one document, with how much each repeats of the one before it."""
        self._record(source)
        items: list[Event] = []
        previous: Chunk | None = None
        for position, chunk in enumerate(self._retriever.chunks):
            if chunk.source != source:
                continue
            same_page = previous is not None and previous.page == chunk.page
            items.append({
                "position": position,
                "page": chunk.page,
                "chars": len(chunk.text),
                "overlap": shared_overlap(previous.text, chunk.text) if same_page else 0,
                "section": chunk.section,
                "text": chunk.text,
            })
            previous = chunk
        return {
            "source": source,
            "chunk_size": self._settings.chunk_size,
            "chunk_overlap": self._settings.chunk_overlap,
            "section_titles": self._retriever.with_sections,
            "chunks": items,
        }

    def chunk_vector(self, position: int, neighbours: int = 5) -> Event:
        """Embeddings: the full vector of one chunk and the chunks whose vectors are closest to it."""
        chunks = self._retriever.chunks
        vectors = self._retriever.vectors
        if vectors is None or not 0 <= position < min(len(chunks), len(vectors)):
            raise LookupError(f"There is no chunk {position}.")
        vector = vectors[position]
        chunk = chunks[position]
        nearest = [h for h in self._retriever.search_vector(vector, neighbours + 1) if h.position != position]
        return {
            "position": position,
            "source": chunk.source,
            "page": chunk.page,
            "section": chunk.section,
            "text": chunk.text,
            "embedded_text": self._retriever.embedding_text(chunk),
            "model": self._settings.embed_model,
            "dimensions": int(vector.shape[0]),
            "norm": round(float(np.linalg.norm(vector)), 3),
            "vector": [round(float(v), 4) for v in vector],
            "neighbours": [self._hit_payload(rank, hit) for rank, hit in enumerate(nearest[:neighbours], start=1)],
        }

    def _record(self, source: str) -> DocumentRecord:
        record = self._documents.get(source)
        if record is None:
            raise LookupError(f"{source} is not in the library.")
        return record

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
            "section": hit.chunk.section,
            "score": round(hit.score, 3),
            "text": hit.chunk.text,
        }
