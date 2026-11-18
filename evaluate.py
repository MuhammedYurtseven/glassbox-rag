"""Measures the demo with the real Ollama models.

    python evaluate.py                      # uses the configured chat model
    python evaluate.py --model qwen2.5:7b   # try another chat model

Reports retrieval quality (Hit@1 / Hit@k), generation speed, and whether the RAG
answer wrongly says "not covered" for questions the notes do answer (or makes
something up for questions they do not).
"""

import argparse
import time

from rag.config import Settings
from rag.ollama_backend import OllamaChat, OllamaEmbedder, make_client
from rag.prompts import NOT_FOUND_TEXT, build_rag_messages
from rag.rerank import CrossEncoderReranker
from rag.retrieval import Retriever
from rag.service import RagService

# (question, file that contains the answer). The questions avoid the wording used in
# the notes, so they have to be matched by meaning rather than by shared words.
RETRIEVAL_SET = [
    ("Why are the dot products scaled before the softmax?", "week01_transformers.md"),
    ("Which kind of model only lets a token look at earlier tokens?", "week01_transformers.md"),
    ("For a fixed compute budget, how should model size and training data be balanced?", "week02_large_language_models.md"),
    ("How can a model learn a task from examples in the prompt without updating its weights?", "week02_large_language_models.md"),
    ("What stops the RL-tuned model from drifting too far from the supervised one?", "week03_alignment.md"),
    ("Can we learn from preference pairs without training a reward model?", "week03_alignment.md"),
    ("Why is producing an image slower than with a GAN?", "week04_diffusion_models.md"),
    ("How does the image generator take the text prompt into account?", "week04_diffusion_models.md"),
    ("Can a model's knowledge be updated without retraining it?", "week05_retrieval_augmented_generation.md"),
    ("Which network wrote the answers in the original retrieval paper?", "week05_retrieval_augmented_generation.md"),
]

# (question, do the notes answer it?)
ANSWER_SET = [
    ("What is the difference between RLHF and DPO?", True),
    ("Why is attention divided by the square root of d_k?", True),
    ("What is latent diffusion?", True),
    ("What did the Chinchilla study find?", True),
    ("How do I sort a list in Python?", False),
    ("When is the final exam?", False),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Ollama chat model, e.g. qwen3:4b-instruct-2507-q4_K_M")
    args = parser.parse_args()

    settings = Settings(chat_model=args.model) if args.model else Settings()
    client = make_client(settings.ollama_host)
    retriever = Retriever(OllamaEmbedder(client, settings.embed_model))
    chat = OllamaChat(client, settings.chat_model, settings.max_new_tokens, settings.context_window)
    reranker = CrossEncoderReranker(settings.rerank_model) if settings.rerank_model else None
    service = RagService(settings, retriever, chat, reranker)

    started = time.perf_counter()
    chunks = service.load_samples()["status"]["chunks"]  # the test questions are about the sample notes
    print(f"Index: {chunks} chunks in {time.perf_counter() - started:.1f} s\n")

    def retrieve(question: str, rerank: bool):
        candidates = retriever.search(question, max(settings.candidates, settings.top_k))
        if rerank and reranker:
            scores = reranker.score(question, [h.chunk.text for h in candidates])
            candidates = [candidates[i] for i in sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)]
        return candidates[: settings.top_k]

    print(f"RETRIEVAL (top {settings.top_k} of {settings.candidates} candidates)")
    print("  vector -> rerank")
    totals = {"vector": [0, 0], "rerank": [0, 0]}  # [hit@1, hit@k]
    for question, source in RETRIEVAL_SET:
        ranks = {}
        for mode in totals:
            sources = [h.chunk.source for h in retrieve(question, rerank=mode == "rerank")]
            ranks[mode] = sources.index(source) + 1 if source in sources else None
            totals[mode][0] += ranks[mode] == 1
            totals[mode][1] += ranks[mode] is not None
        print(f"  {ranks['vector'] or '-':>6} -> {ranks['rerank'] or '-':<6} {question}")
    total = len(RETRIEVAL_SET)
    for mode, (hit1, hitk) in totals.items():
        print(f"  {mode:<7} Hit@1 {hit1 / total:.0%}   Hit@{settings.top_k} {hitk / total:.0%}")
    print()

    print(f"ANSWERS ({settings.chat_model})")
    wrong = 0
    for question, answerable in ANSWER_SET:
        hits = retrieve(question, rerank=True)
        answer, tokens_per_s = chat.complete(build_rag_messages(question, hits))
        said_not_found = answer.startswith(NOT_FOUND_TEXT.rstrip("."))
        correct = said_not_found != answerable
        wrong += not correct
        print(f"  {'ok ' if correct else 'BAD'} {tokens_per_s:5.1f} tok/s  {question}")
        print("        " + answer.replace("\n", " ")[:220])
    print(f"\n  Wrong 'not covered' or made-up answers: {wrong} / {len(ANSWER_SET)}")


if __name__ == "__main__":
    main()
