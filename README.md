# Glassbox RAG — a RAG system you can see inside

A fully local demo of *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (Lewis et al., NeurIPS 2020), built for a Generative AI course.

When a question is asked, the system first retrieves the most relevant chunks of the course notes, then a language model writes the answer from those chunks and cites them (`[1]`, `[2]`). The same model's answer without the notes is shown next to it for comparison.

```
Course notes ─► clean ─► chunk ─► embed (bge-m3) ─► FAISS index
                                                        │
Question ─► embed ─► vector search: 20 candidates ◄─────┘
                              │
                              ▼
            rerank (cross-encoder) ─► best 5 chunks
                              │
                              ▼
                 Language model (Ollama) ─► answer with citations
```

Every answer in the chat has a **How this answer was made** timeline that fills in live: the question vector, the 20 candidates with their cosine scores, the reranked top 5 with how far each chunk moved (↑ from #7), the exact prompt (with the token count reported by the model), and the generation speed.

## Run it

1. Make sure Ollama is running (llama icon in the system tray).
2. Double-click **`baslat.bat`**.
3. The browser opens at <http://127.0.0.1:8000>.

Close the black console window to stop it.

## Share it with classmates

Double-click **`paylas.bat`** (instead of `baslat.bat`). It starts the demo, opens a temporary public link through Cloudflare (free, no account) and prints the **link** and a fresh 6-character **access code**; both are copied to the clipboard.

- Visitors open the link from any browser or phone and enter the code. Nothing to install.
- Visitors can ask questions and add documents; only you, on this computer, can remove documents.
- Everyone shares one knowledge base, and questions are answered one after another on your GPU.
- The link stops working when you close the window; the next run gets a new link and a new code.
- Close any `baslat.bat` window first: `paylas.bat` refuses to put the link in front of a demo started without a code.

Requires `cloudflared` (`winget install Cloudflare.cloudflared`). The tunnel uses HTTP/2, so it also works on networks that block QUIC/UDP.

## One-time setup

1. **NVIDIA driver** 531 or newer (`nvidia-smi` shows the version).
2. **Ollama:** install from <https://ollama.com/download/windows>.
3. **Models:**
   ```
   ollama pull bge-m3
   ollama pull qwen3:4b-instruct-2507-q4_K_M
   ```
4. **Python environment** (Python 3.12):
   ```
   py -3.12 -m venv %USERPROFILE%\.venvs\rag_demo
   %USERPROFILE%\.venvs\rag_demo\Scripts\python -m pip install -r requirements.txt
   ```
   The environment deliberately lives outside the project folder: the project sits on the Desktop, which is synced by OneDrive, and OneDrive would try to upload thousands of environment files.

## Adding course materials

The app starts with an empty library and asks for documents first:

- **Drop files** (PDF, TXT, MD; several at once) onto *Course materials*, or click it to choose them. Each file is read, cleaned, chunked and embedded; a message right under the drop zone says what was added or skipped and why (for example a scanned PDF without a text layer).
- **Try the sample Generative AI notes** loads five short sample lectures from `samples/`, for a quick test without your own files. The example questions only appear while the samples are loaded.
- **×** next to a document removes it; **Remove all** empties the library. Adding a file with the same name as an existing one replaces it.
- **Paste text as a document** adds a typed or pasted text, such as an announcement.

File names are shown as citations, so name them meaningfully (`week03_alignment.pdf`). To have documents loaded automatically at start-up, put them into `notes/`.

Adding or removing a document while the demo runs is the counterpart of the paper's *index hot-swap* experiment: the model is not retrained, only the index changes.

## Settings

Settings are environment variables, defined in `rag/config.py`:

| Variable | Default | Meaning |
|---|---|---|
| `RAG_COURSE_NAME` | Generative AI | Course name in the header |
| `RAG_CHAT_MODEL` | qwen3:4b-instruct-2507-q4_K_M | Ollama language model |
| `RAG_EMBED_MODEL` | bge-m3 | Ollama embedding model |
| `RAG_TOP_K` | 5 | Chunks given to the model per question |
| `RAG_CANDIDATES` | 20 | Candidates from vector search, before reranking |
| `RAG_RERANK_MODEL` | cross-encoder/ms-marco-MiniLM-L-6-v2 | Cross-encoder for reranking (CPU); empty = off |
| `RAG_CHUNK_SIZE` | 600 | Chunk size in characters |
| `RAG_NOTES_DIR` | `notes/` | Documents loaded automatically at start-up (optional) |
| `RAG_SAMPLES_DIR` | `samples/` | Sample notes behind "Try the sample Generative AI notes" |

Example: add `set RAG_COURSE_NAME=CS 4XX Generative AI` to `baslat.bat`, before the `run.py` line.

The example questions for the sample notes are the `SAMPLE_EXAMPLES` list at the top of `web/app.js`.

## Project layout

```
rag/
  config.py          settings
  documents.py       reading PDF/TXT/MD, cleaning (headers/footers, hyphenation)
  chunking.py        sentence-aligned, overlapping chunks
  retrieval.py       FAISS index, cosine-similarity search
  rerank.py          cross-encoder reranking of the candidates
  prompts.py         prompts with and without retrieved notes
  ollama_backend.py  embeddings and chat through Ollama
  service.py         use cases: manage the library, ask
server.py            FastAPI: /api/* endpoints, access code for shared links, web UI
share.py             share link: app + Cloudflare quick tunnel (paylas.bat)
web/                 the UI (HTML, CSS, JS; no build step)
tests/               unit and API tests (fake models, no Ollama needed)
notes/               documents loaded at start-up (empty by default)
samples/             five short sample Generative AI lectures
colab/               the same demo as a Google Colab notebook (backup)
evaluate.py          measurements with the real models
```

Dependencies point one way: `server → service → retrieval/prompts → documents/chunking`. The models (`Embedder`, `ChatModel`) are interfaces, so tests run with fake models.

## Tests and measurements

```
%USERPROFILE%\.venvs\rag_demo\Scripts\python -m pytest
%USERPROFILE%\.venvs\rag_demo\Scripts\python evaluate.py
```

`pytest` uses fake models. `evaluate.py` uses the real ones and reports retrieval quality with and without reranking (Hit@1, Hit@k), generation speed, and whether "not covered" decisions are correct. On the sample notes reranking lifts Hit@1 from 90% to 100%. Add `--model qwen2.5:7b` to try another model.

## Design

The interface follows a calm product-UI pattern: a sidebar for navigation, the knowledge base in the middle, the assistant on the right.

- **Neutral greys** carry the layout; one charcoal is the primary colour (active navigation, primary buttons, the user's messages).
- **Colour only where it means something:** green = indexed, amber = processing, red = failed, blue = a link to a source.
- **One quiet typeface** (Inter) on a small, consistent scale (11 · 12 · 13 · 14 · 16 · 22 px), with tabular figures for numbers.
- The comparison answer (*same model without your documents*) is shown dashed and muted, and collapsed after four lines, so the grounded answer stays the focus.

## Presenting

The talking points, the live demo script and likely questions are kept locally in `PRESENTER_NOTES.md`, which is deliberately not part of the repository.

To test the system end to end, upload `test_files/test_lecture.pdf` and ask the questions in `test_files/test_questions.pdf`; each one lists the expected answer and page.
