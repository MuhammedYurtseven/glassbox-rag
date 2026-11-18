import numpy as np

from rag.chunking import Chunk
from rag.retrieval import Retriever, embedding_text, normalize_rows

from tests.conftest import FakeEmbedder

CHUNKS = [
    Chunk("attention.md", 1, "Self-attention projects each token into a query, a key and a value."),
    Chunk("alignment.md", 1, "RLHF trains a reward model on human preference comparisons."),
    Chunk("diffusion.md", 2, "Diffusion models learn to reverse a gradual noising process."),
]


def test_search_ranks_matching_chunk_first():
    retriever = Retriever(FakeEmbedder())
    retriever.add(CHUNKS)
    hits = retriever.search("how do diffusion models reverse noising", k=2)
    assert hits[0].chunk.source == "diffusion.md"
    assert hits[0].score >= hits[1].score


def test_search_k_is_capped_by_index_size():
    retriever = Retriever(FakeEmbedder())
    retriever.add(CHUNKS)
    assert len(retriever.search("attention", k=10)) == 3


def test_remove_sources_drops_their_chunks():
    retriever = Retriever(FakeEmbedder())
    retriever.add(CHUNKS)
    assert retriever.remove_sources({"diffusion.md"}) == 1
    assert len(retriever) == 2
    assert {h.chunk.source for h in retriever.search("diffusion", k=5)} == {"attention.md", "alignment.md"}


def test_removing_everything_leaves_an_empty_searchable_index():
    retriever = Retriever(FakeEmbedder())
    retriever.add(CHUNKS)
    retriever.remove_sources({c.source for c in CHUNKS})
    assert retriever.vectors is None
    assert retriever.search("anything", k=3) == []
    retriever.add(CHUNKS[:1])
    assert len(retriever.search("query key value", k=3)) == 1


def test_empty_retriever_returns_no_hits():
    assert Retriever(FakeEmbedder()).search("question", k=3) == []


def test_normalize_rows_gives_unit_vectors():
    vectors = normalize_rows(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_embedding_text_prefixes_file_name_as_topic():
    assert embedding_text(Chunk("week03_alignment.pdf", 4, "text")) == "week03 alignment\ntext"
