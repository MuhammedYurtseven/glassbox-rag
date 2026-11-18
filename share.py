"""Shares the demo with classmates through a temporary Cloudflare link.

    python share.py        (or double-click paylas.bat)

Starts the app with a fresh access code, opens a Cloudflare quick tunnel (free, no account)
and prints the public link and the code. Closing the window ends the link.
Visitors must enter the code; they can ask questions and add documents but not remove any.
"""

import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("RAG_PORT", "8000"))
LOCAL_URL = f"http://127.0.0.1:{PORT}"
LINK_PATTERN = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
CODE_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"  # no 0/o or 1/l/i, so the code is easy to read out


def find_cloudflared() -> str | None:
    candidates = [
        shutil.which("cloudflared"),
        r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
        r"C:\Program Files\cloudflared\cloudflared.exe",
    ]
    return next((c for c in candidates if c and Path(c).exists()), None)


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_for_app(app: subprocess.Popen, timeout: float = 180) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if app.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{LOCAL_URL}/api/session", timeout=2):
                return True
        except OSError:
            time.sleep(1)
    return False


def copy_to_clipboard(text: str) -> None:
    try:
        subprocess.run("clip", input=text.encode("utf-16-le"), check=True, shell=True)
    except (OSError, subprocess.CalledProcessError):
        pass


def drain(stream) -> None:
    """Keeps reading cloudflared's log so its pipe never fills up and blocks it."""
    for _ in stream:
        pass


def main() -> int:
    cloudflared = find_cloudflared()
    if not cloudflared:
        print("cloudflared is not installed. Install it with:  winget install Cloudflare.cloudflared")
        return 1
    if port_in_use(PORT):
        # Never put the tunnel in front of an instance that was started without an access code
        print(f"Port {PORT} is already in use: close the other demo window (baslat.bat) first, then try again.")
        return 1

    code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(6))
    env = {
        **os.environ,
        "RAG_ACCESS_CODE": code,
        "RAG_OPEN_BROWSER": os.environ.get("RAG_OPEN_BROWSER", LOCAL_URL),
        "RAG_PORT": str(PORT),
    }
    print("Starting the demo...")
    app = subprocess.Popen([sys.executable, "-X", "utf8", "run.py"], cwd=ROOT, env=env)
    tunnel = None
    try:
        if not wait_for_app(app):
            print("The demo did not start. Is Ollama running?")
            return 1

        print("Opening the share link (this takes a few seconds)...")
        tunnel = subprocess.Popen(
            # HTTP/2 instead of the default QUIC: many home, school and dorm networks block the UDP
            # traffic QUIC needs, and the tunnel then never connects (Cloudflare error 1033)
            [cloudflared, "tunnel", "--url", LOCAL_URL, "--no-autoupdate", "--protocol", "http2"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        )
        link = None
        for line in tunnel.stdout:
            match = LINK_PATTERN.search(line)
            if match:
                link = match.group(0)
                break
        if not link:
            print("Could not open the share link. Check the internet connection and try again.")
            return 1
        threading.Thread(target=drain, args=(tunnel.stdout,), daemon=True).start()

        message = f"RAG demo: {link}\nAccess code: {code}"
        if os.environ.get("RAG_SHARE_CLIPBOARD", "1") == "1":
            copy_to_clipboard(message)
        width = max(len(link), 20) + 22
        print()
        print("+" + "-" * width + "+")
        print(f"|  Share link:   {link}".ljust(width + 1) + "|")
        print(f"|  Access code:  {code}".ljust(width + 1) + "|")
        print("+" + "-" * width + "+")
        print()
        print("Both lines are copied to the clipboard: paste them into the class chat.")
        print("The link can take up to a minute to start working for others.")
        print("Visitors can ask questions and add documents; only you can remove documents.")
        print("Close this window to stop sharing.")
        app.wait()
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        for process in (tunnel, app):
            if process and process.poll() is None:
                process.terminate()


if __name__ == "__main__":
    sys.exit(main())
