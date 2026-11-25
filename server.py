"""HTTP API + static web UI for the RAG demo."""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import tempfile
import threading
import time
import webbrowser
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from rag.config import PROJECT_ROOT, Settings
from rag.documents import SUPPORTED_SUFFIXES
from rag.evaluation import EvalCase
from rag.ollama_backend import OllamaChat, OllamaEmbedder, make_client
from rag.rerank import CrossEncoderReranker
from rag.retrieval import Retriever
from rag.service import RagService

log = logging.getLogger("rag_demo")
WEB_DIR = PROJECT_ROOT / "web"
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
CODE_CHECK_SECONDS = 3.0
RESTART_MESSAGE = (
    "\n*** The Python code changed after the server started (an edit, git pull or git switch).\n"
    "*** The server still runs the old code. Restart it: Ctrl+C, then start it again.\n"
)


def check_models(client, settings: Settings) -> None:
    try:
        installed = {m["model"] for m in client.list()["models"]}
    except Exception as error:  # connection refused, timeout, ...
        raise RuntimeError(
            f"Cannot reach Ollama at {settings.ollama_host}. Make sure the Ollama app is running."
        ) from error

    def is_installed(name: str) -> bool:
        return name in installed or f"{name}:latest" in installed

    missing = [m for m in (settings.embed_model, settings.chat_model) if not is_installed(m)]
    if missing:
        commands = "  ".join(f"ollama pull {m}" for m in missing)
        raise RuntimeError(f"Missing model: {', '.join(missing)}. Run: {commands}")


def load_reranker(model_id: str):
    """The cross-encoder is optional: without it the demo still works, in vector-search order."""
    if not model_id:
        return None
    try:
        print(f"Loading reranker {model_id} (downloaded once, about 90 MB)...")
        reranker = CrossEncoderReranker(model_id)
        reranker.score("warm up", ["warm up"])
        return reranker
    except Exception as error:  # missing package, no internet on the first run, ...
        log.warning("Reranker unavailable (%s); answers will use vector-search order.", error)
        return None


def code_fingerprint() -> str:
    """A hash of the Python code the server runs. Python loads it once, at start-up; if the files change
    afterwards (an edit, git pull, git switch), the running server is older than the code on disk."""
    digest = hashlib.sha256()
    for path in sorted([PROJECT_ROOT / "server.py", *(PROJECT_ROOT / "rag").glob("*.py")]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


async def watch_code(started_with: str) -> None:
    """Says once, in the server's terminal, when the code on disk no longer matches the code that runs."""
    while True:
        await asyncio.sleep(CODE_CHECK_SECONDS)
        if code_fingerprint() != started_with:
            print(RESTART_MESSAGE, flush=True)
            return


def warm_up(chat: OllamaChat) -> None:
    """Loads the chat model into GPU memory so the first question is not slow."""
    try:
        for _ in chat.stream([{"role": "user", "content": "Merhaba"}]):
            break
    except Exception:
        log.warning("Could not warm up the chat model; the first question may be slow.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    client = make_client(settings.ollama_host)
    check_models(client, settings)

    chat = OllamaChat(client, settings.chat_model, settings.max_new_tokens, settings.context_window)
    reranker = load_reranker(settings.rerank_model)
    service = RagService(settings, Retriever(OllamaEmbedder(client, settings.embed_model), settings.section_titles), chat, reranker)

    preload = sorted(p for p in settings.notes_dir.glob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
    if preload:
        print(f"Indexing {len(preload)} documents from {settings.notes_dir} ...")
        result = service.add_files(preload)
        print(f"{result['status']['chunks']} chunks indexed.")
    else:
        print("No documents in notes/ yet: add them from the web page.")

    threading.Thread(target=warm_up, args=(chat,), daemon=True).start()
    app.state.service = service
    app.state.access_code = settings.access_code
    watcher = asyncio.create_task(watch_code(code_fingerprint()))

    url = os.environ.get("RAG_OPEN_BROWSER")
    if url:
        threading.Timer(0.5, webbrowser.open, args=[url]).start()
    print(f"Ready: {url or 'http://127.0.0.1:' + os.environ.get('RAG_PORT', '8000')}")
    try:
        yield
    finally:
        watcher.cancel()


app = FastAPI(title="RAG demo", lifespan=lifespan)


def service_of(request: Request) -> RagService:
    return request.app.state.service


# ---------------------------------------------------------------- sharing: access code and guests
#
# share.py exposes the app through a Cloudflare tunnel. The tunnel connects from this machine,
# so the client address is always 127.0.0.1; what tells a visitor apart is the CF-Connecting-IP
# header that Cloudflare adds to every request it forwards. Local requests never carry it.

ACCESS_COOKIE = "rag_access"
OPEN_PATHS = {"/api/session", "/api/login"}


def is_guest(request: Request) -> bool:
    return "cf-connecting-ip" in request.headers or "x-forwarded-for" in request.headers


def access_token(code: str) -> str:
    return hashlib.sha256(f"rag-demo:{code}".encode()).hexdigest()


def is_authorized(request: Request) -> bool:
    code = getattr(request.app.state, "access_code", "")
    if not code or not is_guest(request):
        return True
    return hmac.compare_digest(request.cookies.get(ACCESS_COOKIE, ""), access_token(code))


@app.middleware("http")
async def guard_guests(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path not in OPEN_PATHS:
        if not is_authorized(request):
            return JSONResponse({"detail": "Enter the access code to continue."}, status_code=401)
        if is_guest(request) and request.method == "DELETE":
            return JSONResponse({"detail": "Only the presenter can remove documents."}, status_code=403)
    return await call_next(request)


class Login(BaseModel):
    code: str = Field(max_length=64)


@app.get("/api/session")
def session(request: Request):
    guest = is_guest(request)
    return {"guest": guest, "authorized": is_authorized(request), "can_remove": not guest}


@app.post("/api/login")
def login(body: Login, request: Request, response: Response):
    code = getattr(request.app.state, "access_code", "")
    if code and not hmac.compare_digest(body.code.strip().lower(), code.lower()):
        time.sleep(1)  # slows down guessing
        raise HTTPException(status_code=401, detail="Wrong access code.")
    response.set_cookie(ACCESS_COOKIE, access_token(code), httponly=True, samesite="lax", max_age=12 * 3600)
    return {"authorized": True}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    compare: bool = True


class TextDocument(BaseModel):
    name: str = Field(default="new_note.txt", max_length=120)
    text: str = Field(min_length=1, max_length=200_000)


@app.get("/api/status")
def status(request: Request):
    return service_of(request).status()


@app.get("/api/map")
def map_points(request: Request):
    return service_of(request).map_points()


@app.post("/api/ask")
def ask(body: AskRequest, request: Request):
    service = service_of(request)

    def events() -> Iterator[str]:
        try:
            for event in service.ask(body.question.strip(), body.compare):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as error:  # surfaced in the UI instead of a silently broken stream
            log.exception("Failed to answer a question")
            yield f"data: {json.dumps({'type': 'error', 'message': str(error)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def bad_request(error: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(error))


@app.post("/api/documents/text")
def add_text(body: TextDocument, request: Request):
    try:
        return service_of(request).add_text(body.name, body.text)
    except ValueError as error:
        raise bad_request(error) from error


@app.post("/api/documents/file")
async def add_file(request: Request):
    # Raw body + file name header: avoids a multipart dependency for a single file.
    # Header values must be ASCII, so the browser sends the file name URL-encoded ("é" -> "%C3%A9").
    name = Path(unquote(request.headers.get("X-Filename", ""))).name
    if not name.lower().endswith(SUPPORTED_SUFFIXES):
        raise HTTPException(status_code=400, detail="Only PDF, TXT and MD files can be added.")
    content = await request.body()
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="The file is empty or larger than 30 MB.")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / name
        path.write_bytes(content)
        try:
            # Embedding blocks for a while; keep it off the event loop
            return await run_in_threadpool(service_of(request).add_files, [path])
        except ValueError as error:
            raise bad_request(error) from error
        except Exception as error:  # a corrupt or encrypted PDF raises the PDF library's own errors
            log.exception("Could not read %s", name)
            raise HTTPException(status_code=400, detail=f"Could not read {name}: {error}") from error


@app.post("/api/documents/file/stream")
async def add_file_streaming(request: Request):
    """Same as /api/documents/file, but streams an event after each Prepare stage
    (document read, parsed, chunked, embedded), so the UI can show them in order."""
    name = Path(unquote(request.headers.get("X-Filename", ""))).name
    if not name.lower().endswith(SUPPORTED_SUFFIXES):
        raise HTTPException(status_code=400, detail="Only PDF, TXT and MD files can be added.")
    content = await request.body()
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="The file is empty or larger than 30 MB.")
    service = service_of(request)

    def events() -> Iterator[str]:
        # The temporary file must outlive the request handler: the stream reads it later
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder) / name
            path.write_bytes(content)
            try:
                for event in service.add_file_streaming(path):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except Exception as error:
                log.exception("Failed to add %s", name)
                yield f"data: {json.dumps({'type': 'error', 'message': str(error)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/documents/sample")
def load_samples(request: Request):
    return service_of(request).load_samples()


@app.delete("/api/documents/{source}")
def remove_document(source: str, request: Request):
    try:
        return service_of(request).remove(source)
    except ValueError as error:
        raise bad_request(error) from error


@app.delete("/api/documents")
def clear_documents(request: Request):
    return service_of(request).clear()


# ---------------------------------------------------------------- pipeline view: one stage at a time

def not_found(error: Exception) -> HTTPException:
    return HTTPException(status_code=404, detail=str(error))


@app.get("/api/pipeline/documents/{source}/pages")
def document_pages(source: str, request: Request):
    try:
        return service_of(request).document_pages(source)
    except LookupError as error:
        raise not_found(error) from error


@app.get("/api/pipeline/documents/{source}/chunks")
def document_chunks(source: str, request: Request):
    try:
        return service_of(request).document_chunks(source)
    except LookupError as error:
        raise not_found(error) from error


@app.get("/api/pipeline/chunks/{position}/vector")
def chunk_vector(position: int, request: Request):
    try:
        return service_of(request).chunk_vector(position)
    except LookupError as error:
        raise not_found(error) from error


class EvalCaseBody(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    source: str | None = Field(default=None, max_length=255)  # None: the documents do not cover it
    page: int | None = Field(default=None, ge=1)
    answer: str | None = Field(default=None, max_length=300)  # what a correct answer contains

    def to_case(self) -> EvalCase:
        return EvalCase(self.question.strip(), self.source or None, self.page, (self.answer or "").strip() or None)


class EvaluationRequest(BaseModel):
    cases: list[EvalCaseBody] = Field(max_length=50)


@app.get("/api/evaluation/cases")
def suggested_cases(request: Request):
    return service_of(request).suggested_cases()


@app.post("/api/evaluation")
def evaluate(body: EvaluationRequest, request: Request):
    try:
        return service_of(request).evaluate([c.to_case() for c in body.cases])
    except ValueError as error:
        raise bad_request(error) from error


@app.post("/api/evaluation/answers")
def evaluate_answers(body: EvaluationRequest, request: Request):
    """Answers every test question with the full pipeline and checks it; one event per question."""
    cases = [c.to_case() for c in body.cases]
    stream = service_of(request).evaluate_answers(cases)
    try:
        first = next(stream)  # input errors become a 400 before the stream starts
    except ValueError as error:
        raise bad_request(error) from error

    def events() -> Iterator[str]:
        try:
            yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
            for event in stream:
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as error:
            log.exception("Failed to check the answers")
            yield f"data: {json.dumps({'type': 'error', 'message': str(error)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


class RevalidatedStaticFiles(StaticFiles):
    """Static files the browser must re-check before reuse, so UI edits show up on a normal reload."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", RevalidatedStaticFiles(directory=WEB_DIR, html=True), name="web")
