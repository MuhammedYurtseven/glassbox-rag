"""Prompts for the two answers shown side by side: the model alone and the model with retrieved notes."""

from rag.retrieval import Hit

NOT_FOUND_TEXT = "This is not covered in the course notes."
NOT_FOUND_TEXT_TR = "Bu bilgi ders notlarında yok."
NOT_FOUND_PHRASES = (NOT_FOUND_TEXT, NOT_FOUND_TEXT_TR)  # how a "not covered" answer starts

PLAIN_SYSTEM_PROMPT = (
    "You are a teaching assistant for a university course. "
    "Answer the question briefly and clearly, in the same language as the question."
)

RAG_SYSTEM_PROMPT = f"""You are a teaching assistant for a university course. Answer the student's question using the course note excerpts provided.

Rules:
- Base your answer on the excerpts; do not add facts that are not in them.
- If an excerpt contains the answer, even partially, answer with what it says.
- Cite the excerpt you used at the end of the sentence, like [1].
- Only if none of the excerpts is relevant to the question, reply exactly: "{NOT_FOUND_TEXT}" If the question is not in English, reply with a natural translation of that sentence instead (in Turkish: "{NOT_FOUND_TEXT_TR}").
- Answer in the same language as the question, even if the excerpts are in another language.
- Keep the answer short and clear."""


def build_plain_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": PLAIN_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{rank}] ({hit.chunk.source}, page {hit.chunk.page})\n{hit.chunk.text}"
        for rank, hit in enumerate(hits, start=1)
    )


def build_rag_messages(question: str, hits: list[Hit]) -> list[dict[str, str]]:
    # The question comes last, right where the model starts writing
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": f"Course note excerpts:\n\n{format_context(hits)}\n\nQuestion: {question}"},
    ]
