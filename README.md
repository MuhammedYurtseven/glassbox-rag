# Glassbox RAG

A local Retrieval-Augmented Generation assistant that shows how every answer is made.

You add documents (PDF, TXT or MD) and ask questions about them. Each answer cites the passages it is based on, and every stage behind it can be opened and inspected: parsing, chunking, embeddings, vector search, reranking and the exact prompt sent to the model. Everything runs on your own machine.

## Features

- Answers grounded in your documents, with numbered citations
- Two-stage retrieval: vector search with bge-m3 and FAISS, then cross-encoder reranking
- A Pipeline view of every stage, with the real data of each one
- Document structure: headings from PDF font sizes and Markdown titles, shown per section
- Evaluation on your own test questions: retrieval Hit@1 and Hit@k for keyword search (BM25), vector search and reranking, and an answer check that also tests saying "not covered"
- A side-by-side answer from the same model without your documents, to show what retrieval changes
- Documents can be added or removed at any time; nothing is retrained

## How it works

```
documents → clean → chunk → embed (bge-m3) → FAISS index
question  → embed → 20 nearest chunks → rerank (cross-encoder) → top 5 → LLM → cited answer
```

## Project structure

```
rag/       pipeline: documents, chunking, retrieval, reranking, prompts, model client
server.py  FastAPI API and static web UI
web/       interface (HTML, CSS, JS; no build step)
tests/     unit and API tests
samples/   sample documents
```

## Background

The retrieve-then-generate design follows P. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020 ([arXiv:2005.11401](https://arxiv.org/abs/2005.11401)). Unlike the paper, nothing is trained end to end: pretrained embedding, reranking and language models are combined through the prompt, so knowledge is updated by adding or removing a document.
