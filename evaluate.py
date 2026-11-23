"""Measures the demo with the real Ollama models.

    python evaluate.py                      # uses the configured chat model
    python evaluate.py --model qwen2.5:7b   # try another chat model

Reports retrieval quality (Hit@1 / Hit@k for BM25, vector search and reranking) and
answer quality: does the answer contain the expected answer, and does it say "not
covered" for questions the notes do not answer? Both are the same checks the
Evaluation stage of the web UI runs.
"""

import argparse
import time

from rag.config import Settings
from rag.evaluation import SAMPLE_CASES
from rag.ollama_backend import OllamaChat, OllamaEmbedder, make_client
from rag.rerank import CrossEncoderReranker
from rag.retrieval import Retriever
from rag.service import RagService

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Ollama chat model, e.g. qwen3:4b-instruct-2507-q4_K_M")
    args = parser.parse_args()

    settings = Settings(chat_model=args.model) if args.model else Settings()
    client = make_client(settings.ollama_host)
    chat = OllamaChat(client, settings.chat_model, settings.max_new_tokens, settings.context_window)
    reranker = CrossEncoderReranker(settings.rerank_model) if settings.rerank_model else None
    service = RagService(settings, Retriever(OllamaEmbedder(client, settings.embed_model), settings.section_titles), chat, reranker)

    started = time.perf_counter()
    chunks = service.load_samples()["status"]["chunks"]  # the test questions are about the sample notes
    print(f"Index: {chunks} chunks in {time.perf_counter() - started:.1f} s\n")

    report = service.evaluate(SAMPLE_CASES)
    print(f"RETRIEVAL (top {report['top_k']} of {report['candidates']} candidates)")
    titles = "with" if report["section_titles"] else "without"
    other = "without" if report["section_titles"] else "with"
    print(f"  vector ({titles} section titles) -> rerank   [vector {other} section titles]")
    for result in report["results"]:
        other_rank = result["comparison_rank"] or "-"
        print(f"  {result['vector_rank'] or '-':>6} -> {result['rerank_rank'] or '-':<6} [{other_rank:>2}]  {result['question']}")
    for mode in ("bm25", "vector", "rerank", "comparison"):
        if report[mode]:
            print(f"  {mode:<10} Hit@1 {report[mode]['hit_1']:.0%}   Hit@{report['top_k']} {report[mode]['hit_k']:.0%}")
    print()

    print(f"ANSWERS ({settings.chat_model}): must contain the expected answer, or say 'not covered'")
    for event in service.evaluate_answers(SAMPLE_CASES):
        if event["type"] == "answer":
            print(f"  {'ok ' if event['correct'] else 'BAD'} {event['ms']:>6} ms  {event['question']}")
            print("        " + event["answer"].replace("\n", " ")[:220])
        else:
            print(f"\n  Correct: {event['correct']} / {event['cases']}"
                  f"  (answerable {event['covered']['correct']}/{event['covered']['cases']},"
                  f" not covered {event['uncovered']['correct']}/{event['uncovered']['cases']})")


if __name__ == "__main__":
    main()
