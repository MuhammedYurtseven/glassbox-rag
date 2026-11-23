# Glassbox RAG

A fully local Retrieval-Augmented Generation assistant that shows how every answer is made.

Upload documents (PDF, TXT or MD) and ask questions about them. Each answer cites the passages it is based on, and a Pipeline page shows every stage behind it: parsing, chunking, embeddings, the vector search, the reranking and the exact prompt sent to the model. Nothing leaves the machine: embeddings, reranking and generation all run locally.

## Features

- Answers grounded in your documents, with numbered citations
- Two-stage retrieval: vector search with bge-m3 and FAISS, then cross-encoder reranking
- A Pipeline page that walks through all nine stages (document → parsing → chunking → embeddings → retrieval → reranking → context → answer → evaluation) with the real data of each stage
- Built-in evaluation on your own test questions: retrieval Hit@1 / Hit@k for keyword search (BM25), vector search and reranking, a Hit@k curve over k, and an answer check (expected answer, or "not covered" when the documents do not answer)
- Document structure: headings from PDF font sizes and Markdown titles, shown per section; an experiment that embeds each chunk with its section title and measures the effect
- Side-by-side comparison with the same model answering without your documents
- Add or remove documents while it runs, without retraining anything
- Runs offline on a consumer GPU through Ollama; optional share link protected by an access code

## How it works

```
documents → clean → chunk → embed (bge-m3) → FAISS index
question  → embed → 20 nearest chunks → rerank (cross-encoder) → top 5 → LLM → cited answer
```

## Quick start

Requirements: Windows, Python 3.12, [Ollama](https://ollama.com), and ideally an NVIDIA GPU with 6 GB or more.

```bash
ollama pull bge-m3
ollama pull qwen3:4b-instruct-2507-q4_K_M
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Start it with `baslat.bat` (or `.venv\Scripts\python run.py`) and open <http://127.0.0.1:8000>.

To let others try it from their own browser, run `paylas.bat` instead. It prints a temporary public link and an access code (requires [cloudflared](https://github.com/cloudflare/cloudflared)).

## Configuration

Set environment variables to change the defaults in `rag/config.py`:

| Variable | Default |
|---|---|
| `RAG_CHAT_MODEL` | `qwen3:4b-instruct-2507-q4_K_M` |
| `RAG_EMBED_MODEL` | `bge-m3` |
| `RAG_RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` (empty to disable) |
| `RAG_CANDIDATES` / `RAG_TOP_K` | `20` / `5` |
| `RAG_CHUNK_SIZE` | `600` characters |
| `RAG_SECTION_TITLES` | `0` (set to `1` to embed each chunk with its section title) |

## Testing

```bash
.venv\Scripts\python -m pytest
.venv\Scripts\python evaluate.py
```

The unit tests use fake models. `evaluate.py` runs the real models on the sample documents. On the 19 built-in questions (sample notes and `test_files/test_lecture.pdf`), retrieval Hit@1 is 74% with BM25, 95% with vector search and 100% after reranking, and 21 of 21 answer checks pass, including questions the documents do not cover. `test_files/` contains the test document and a question sheet with expected answers.

## Project structure

```
rag/       pipeline: documents, chunking, retrieval, reranking, prompts, Ollama client
server.py  FastAPI API and static web UI
web/       interface (HTML, CSS, JS; no build step)
tests/     unit and API tests
samples/   sample documents for a quick try
```

## Background

The retrieve-then-generate design follows P. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020 ([arXiv:2005.11401](https://arxiv.org/abs/2005.11401)). Unlike the paper, nothing is trained end to end: pretrained embedding, reranking and language models are combined through the prompt, which also means knowledge can be updated by adding or removing a document.
