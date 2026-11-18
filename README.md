# Glassbox RAG

A fully local Retrieval-Augmented Generation assistant that shows how every answer is made.

Upload course notes (PDF, TXT or MD) and ask questions. Each answer cites the passages it is based on, and a step-by-step trace shows the question embedding, the vector search, the reranking and the exact prompt sent to the model. Built as a live demo of Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (NeurIPS 2020).

## Features

- Answers grounded in your documents, with numbered citations
- Two-stage retrieval: vector search with bge-m3 and FAISS, then cross-encoder reranking
- A live trace of every pipeline step for each answer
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

## Testing

```bash
.venv\Scripts\python -m pytest
.venv\Scripts\python evaluate.py
```

The unit tests use fake models. `evaluate.py` runs the real models on the sample notes: reranking raises retrieval Hit@1 from 90% to 100%, and all six answer checks pass, including questions the notes do not cover. `test_files/` contains a test lecture and a question sheet with expected answers.

## Project structure

```
rag/       pipeline: documents, chunking, retrieval, reranking, prompts, Ollama client
server.py  FastAPI API and static web UI
web/       interface (HTML, CSS, JS; no build step)
tests/     unit and API tests
samples/   sample Generative AI lecture notes
colab/     Google Colab version of the demo
```

## Reference

P. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
