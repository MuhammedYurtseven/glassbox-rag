"""Test questions with known answers, and how answers are checked.

A case names where the answer is (document, optionally page) for the retrieval check, and what the
answer must contain for the answer check. A case without a source is a question the documents do
not cover: the right answer is to say so. The questions avoid the wording of the documents, so they
have to be matched by meaning rather than shared words.
"""

import re
import unicodedata
from dataclasses import dataclass

from rag.prompts import NOT_FOUND_PHRASES


@dataclass(frozen=True)
class EvalCase:
    question: str
    source: str | None = None  # file that contains the answer; None = the documents do not cover it
    page: int | None = None    # page that contains it; None accepts any page of the file
    answer: str | None = None  # text the answer must contain; alternatives separated by "|"


def normalize(text: str) -> str:
    """Lower case, letters and digits only: "10,000", "10.000" and "10 000" all become "10000"."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def says_not_covered(answer: str) -> bool:
    start = normalize(answer)[:80]
    return any(start.startswith(normalize(phrase)) for phrase in NOT_FOUND_PHRASES)


def contains_expected(answer: str, expected: str) -> bool:
    """Lenient exact match: the answer contains one of the expected alternatives (the paper scores
    short answers by Exact Match; a sentence-long answer needs "contains" instead)."""
    text = normalize(answer)
    return any(normalize(option) and normalize(option) in text for option in expected.split("|"))


def answer_is_correct(case: EvalCase, answer: str) -> bool:
    if case.source is None:
        return says_not_covered(answer)
    return not says_not_covered(answer) and contains_expected(answer, case.answer or "")


SAMPLE_CASES = [
    EvalCase("Why are the dot products scaled before the softmax?", "week01_transformers.md", answer="gradient"),
    EvalCase("Which kind of model only lets a token look at earlier tokens?", "week01_transformers.md", answer="decoder|causal"),
    EvalCase("For a fixed compute budget, how should model size and training data be balanced?", "week02_large_language_models.md"),
    EvalCase("How can a model learn a task from examples in the prompt without updating its weights?", "week02_large_language_models.md", answer="in-context|few-shot"),
    EvalCase("What stops the RL-tuned model from drifting too far from the supervised one?", "week03_alignment.md", answer="KL"),
    EvalCase("Can we learn from preference pairs without training a reward model?", "week03_alignment.md", answer="DPO|Direct Preference"),
    EvalCase("Why is producing an image slower than with a GAN?", "week04_diffusion_models.md", answer="step"),
    EvalCase("How does the image generator take the text prompt into account?", "week04_diffusion_models.md", answer="cross-attention"),
    EvalCase("Can a model's knowledge be updated without retraining it?", "week05_retrieval_augmented_generation.md", answer="index"),
    EvalCase("Which network wrote the answers in the original retrieval paper?", "week05_retrieval_augmented_generation.md", answer="BART"),
    EvalCase("How do I sort a list in Python?"),
]

# test_files/test_lecture.pdf, including Turkish questions about the English document
TEST_LECTURE_CASES = [
    EvalCase("By how much does LoRA cut the number of trainable parameters?", "test_lecture.pdf", 2, "10,000|10000"),
    EvalCase("Why does LoRA not slow the model down at inference time?", "test_lecture.pdf", 2, "added|merge|same shape|same speed"),
    EvalCase("What is the 4-bit data type introduced by QLoRA?", "test_lecture.pdf", 3, "NF4|NormalFloat"),
    EvalCase("How big a model can be fine-tuned on one 48 GB GPU?", "test_lecture.pdf", 3, "65"),
    EvalCase("How much memory do the weights of a 7B model need in 4-bit?", "test_lecture.pdf", 4, "3.5"),
    EvalCase("When is the lab assignment due?", "test_lecture.pdf", 5, "12 December|December 12"),
    EvalCase("When can students ask questions about the lab in person?", "test_lecture.pdf", 5, "Wednesday"),
    EvalCase("QLoRA hangi 4-bit veri tipini tanıttı?", "test_lecture.pdf", 3, "NF4|NormalFloat"),
    EvalCase("Laboratuvar ödevinin son teslim tarihi ne zaman?", "test_lecture.pdf", 5, "12 Aralık|Aralık 12|12 December"),
    EvalCase("Who won the 2022 FIFA World Cup?"),
    EvalCase("2022 Dünya Kupası'nı kim kazandı?"),
]

BUILT_IN_CASES = SAMPLE_CASES + TEST_LECTURE_CASES
