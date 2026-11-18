"""Starts the demo and opens it in the browser: python run.py"""

import os

import uvicorn

HOST = "127.0.0.1"
PORT = int(os.environ.get("RAG_PORT", "8000"))

if __name__ == "__main__":
    os.environ.setdefault("RAG_OPEN_BROWSER", f"http://{HOST}:{PORT}")
    uvicorn.run("server:app", host=HOST, port=PORT, log_level="warning")
