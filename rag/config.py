"""Application settings. Every value can be overridden with an environment variable."""

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(f"RAG_{name}", default)


@dataclass(frozen=True)
class Settings:
    course_name: str = field(default_factory=lambda: _env("COURSE_NAME", "Generative AI"))
    # Documents in notes_dir are loaded at start-up (optional); samples_dir backs "Try the sample notes"
    notes_dir: Path = field(default_factory=lambda: Path(_env("NOTES_DIR", str(PROJECT_ROOT / "notes"))))
    samples_dir: Path = field(default_factory=lambda: Path(_env("SAMPLES_DIR", str(PROJECT_ROOT / "samples"))))

    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://127.0.0.1:11434"))
    chat_model: str = field(default_factory=lambda: _env("CHAT_MODEL", "qwen3:4b-instruct-2507-q4_K_M"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "bge-m3"))

    # When set, visitors coming through the share tunnel must enter this code (see share.py)
    access_code: str = field(default_factory=lambda: _env("ACCESS_CODE", ""))

    # Two-stage retrieval: vector search finds CANDIDATES chunks, the cross-encoder keeps the best TOP_K.
    # An empty RAG_RERANK_MODEL turns reranking off (vector order is used as is).
    rerank_model: str = field(default_factory=lambda: _env("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    candidates: int = field(default_factory=lambda: int(_env("CANDIDATES", "20")))

    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "600")))
    # Embed each chunk together with the title of its section (detected from font size or Markdown
    # headings). Off by default: on the bundled test questions it lowered vector-search Hit@1
    # (94.7% -> 84.2%); the Evaluation stage measures both settings on your own documents.
    section_titles: bool = field(
        default_factory=lambda: _env("SECTION_TITLES", "0").strip().lower() in ("1", "true", "yes", "on")
    )
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    max_new_tokens: int = field(default_factory=lambda: int(_env("MAX_NEW_TOKENS", "400")))
    context_window: int = field(default_factory=lambda: int(_env("CONTEXT_WINDOW", "4096")))

    @property
    def chunk_overlap(self) -> int:
        return self.chunk_size // 4
