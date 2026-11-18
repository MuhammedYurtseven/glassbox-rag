"""The answer stream exposes every pipeline stage, in order, with real data."""

from rag.config import Settings
from rag.rerank import looks_english, to_relevance
from rag.retrieval import Retriever
from rag.service import RagService

from tests.conftest import FakeEmbedder, FakeReranker

STAGES = ["embedding", "candidates", "reranked", "sources", "prompt"]


def stage_events(events):
    return {e["type"]: e for e in events if e["type"] in STAGES + ["done"]}


def test_stages_arrive_in_pipeline_order(service):
    kinds = [e["type"] for e in service.ask("What does DPO remove?")]
    first_seen = [k for i, k in enumerate(kinds) if k not in kinds[:i]]
    assert first_seen == STAGES + ["rag", "plain", "done"]


def test_embedding_stage_reports_the_vector(service):
    embedding = stage_events(service.ask("What is DPO?"))["embedding"]
    assert embedding["dimensions"] == FakeEmbedder.dim
    assert len(embedding["preview"]) == 6
    assert embedding["ms"] >= 0


def test_vector_search_returns_the_wide_net(service, settings):
    candidates = stage_events(service.ask("What is DPO?"))["candidates"]
    assert len(candidates["hits"]) == settings.candidates
    assert [h["rank"] for h in candidates["hits"]] == list(range(1, settings.candidates + 1))
    scores = [h["score"] for h in candidates["hits"]]
    assert scores == sorted(scores, reverse=True)
    # every candidate carries its text and id, so the UI can show what was actually found
    assert all(h["text"] and isinstance(h["position"], int) for h in candidates["hits"])


def test_reranked_items_point_back_to_candidates(service):
    events = stage_events(service.ask("What is DPO?"))
    by_position = {h["position"]: h for h in events["candidates"]["hits"]}
    for item in events["reranked"]["ranking"]:
        candidate = by_position[item["position"]]
        assert candidate["rank"] == item["vector_rank"]
        assert candidate["score"] == item["cosine"]


def test_reranker_reorders_candidates_and_keeps_top_k(chat):
    # The keyword appears only in the diffusion notes, which plain vector search ranks low for this question.
    # Candidates cover the whole sample index (20 chunks), so the diffusion chunk is surely in the net.
    settings = Settings(samples_dir=Settings().samples_dir, top_k=3, candidates=30)
    reranker = FakeReranker(keyword="classifier-free guidance")
    rag = RagService(settings, Retriever(FakeEmbedder()), chat, reranker)
    rag.load_samples()
    events = stage_events(rag.ask("How do models learn from human preference comparisons?"))

    ranking = events["reranked"]["ranking"]
    assert events["reranked"]["model"] == "fake-cross-encoder"
    assert events["reranked"]["kept"] == settings.top_k
    assert ranking[0]["relevance"] == 0.9 and ranking[0]["source"] == "week04_diffusion_models.md"
    assert ranking[0]["vector_rank"] > 1  # it moved up

    sources = events["sources"]["hits"]
    assert len(sources) == settings.top_k
    assert sources[0]["source"] == "week04_diffusion_models.md"
    assert sources[0]["vector_rank"] == ranking[0]["vector_rank"]


def test_without_reranker_vector_order_is_kept(settings, chat):
    rag = RagService(settings, Retriever(FakeEmbedder()), chat, reranker=None)
    rag.load_samples()
    events = stage_events(rag.ask("What is DPO?"))
    assert events["reranked"]["model"] is None
    assert [r["vector_rank"] for r in events["reranked"]["ranking"]] == list(range(1, settings.candidates + 1))
    assert all(r["relevance"] is None for r in events["reranked"]["ranking"])


def test_prompt_stage_shows_what_the_model_reads(service, settings):
    prompt = stage_events(service.ask("What is DPO?"))["prompt"]
    assert prompt["chunks"] == settings.top_k
    assert prompt["messages"][-1]["content"].endswith("Question: What is DPO?")
    assert prompt["approx_tokens"] == round(prompt["characters"] / 4)


def test_done_reports_generation_statistics(service):
    done = stage_events(service.ask("What is DPO?", compare=False))["done"]
    assert done["model"] == "fake-model"
    assert done["first_token_s"] is not None
    assert done["prompt_tokens"] == 120 and done["output_tokens"] == 2 and done["tokens_per_s"] == 50.0


def test_status_reports_the_reranker(service, settings):
    status = service.status()
    assert status["rerank_model"] == "fake-cross-encoder"
    assert status["candidates"] == settings.candidates


def test_english_only_reranker_is_skipped_for_other_languages(settings, chat):
    reranker = FakeReranker(keyword="dpo", english_only=True)
    rag = RagService(settings, Retriever(FakeEmbedder()), chat, reranker)
    rag.load_samples()

    turkish = stage_events(rag.ask("DPO ile RLHF arasındaki fark nedir?"))["reranked"]
    assert turkish["skipped"] and reranker.calls == 0
    assert [r["vector_rank"] for r in turkish["ranking"]] == list(range(1, len(turkish["ranking"]) + 1))

    english = stage_events(rag.ask("What is the difference between DPO and RLHF?"))["reranked"]
    assert english["skipped"] is None and reranker.calls == 1


def test_english_only_reranker_is_skipped_for_non_english_documents(settings, chat):
    reranker = FakeReranker(english_only=True)
    rag = RagService(settings, Retriever(FakeEmbedder()), chat, reranker)
    rag.add_text("hayvanlar.txt", "Kediler genellikle on iki ile on beş yıl yaşar. Köpeklerin ömrü ırka göre değişir.")
    reranked = stage_events(rag.ask("How long do cats live?"))["reranked"]
    assert "another language" in reranked["skipped"] and reranker.calls == 0


def test_looks_english():
    assert looks_english("What is the difference between RLHF and DPO?")
    assert looks_english("Why is attention divided by sqrt(d_k)?")
    assert not looks_english("Kediler ne kadar yaşar?")
    assert not looks_english("kediler ne kadar yasar")  # no Turkish letters, but Turkish words
    assert not looks_english("RLHF ile DPO arasındaki fark nedir?")


def test_relevance_normalisation():
    assert to_relevance([0.2, 0.9]) == [0.2, 0.9]  # already probabilities
    logits = to_relevance([-4.0, 0.0, 4.0])
    assert logits[1] == 0.5 and logits[0] < 0.05 and logits[2] > 0.95


def test_candidates_never_fewer_than_top_k(chat):
    settings = Settings(samples_dir=Settings().samples_dir, top_k=5, candidates=2)
    rag = RagService(settings, Retriever(FakeEmbedder()), chat, FakeReranker())
    rag.load_samples()
    assert len(stage_events(rag.ask("What is DPO?"))["sources"]["hits"]) == 5
