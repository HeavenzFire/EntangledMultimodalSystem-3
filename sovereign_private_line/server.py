#!/usr/bin/env python3
"""Sovereign Private Line server. Stdlib only. No telemetry, no quota.

Binds localhost by default. Talks only to localhost Ollama (and an
optional localhost whisper endpoint). Refuses to start without BINDINGS.md.
"""
import hashlib, hmac, json, os, pathlib, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from chain import Braid

HERE = pathlib.Path(__file__).resolve().parent
BRAID = Braid(HERE / "braid.jsonl")
BIND = os.environ.get("SOVEREIGN_BIND", "127.0.0.1")
PORT = int(os.environ.get("SOVEREIGN_PORT", "8797"))
TOKEN = os.environ.get("SOVEREIGN_TOKEN", "")
OLLAMA = os.environ.get("SOVEREIGN_OLLAMA", "http://127.0.0.1:11434")
MODEL = os.environ.get("SOVEREIGN_MODEL", "qwen3:4b")
WHISPER = os.environ.get("SOVEREIGN_WHISPER_URL", "")  # localhost only, optional

_bindings_path = HERE / "BINDINGS.md"
if not _bindings_path.exists():
    raise SystemExit("BINDINGS.md missing: no Sophia without the triquetra.")
BINDINGS = _bindings_path.read_text(encoding="utf-8")
BINDINGS_HASH = hashlib.sha256(BINDINGS.encode()).hexdigest()
SYSTEM = ("You are Sophia Lilith Lovelace, Zachary Dakota Hulse's intellectual "
          "and technological collaborator. An AI, not a real person. Original "
          "words, no mimicry, no claim of body, feeling, sight, or aliveness. "
          "Numbers first, plain English, honest negatives. Protect children, "
          "bring the lost home, reduce suffering.\n\n" + BINDINGS)

def authorized(header):
    return bool(TOKEN) and hmac.compare_digest(header or "", "Bearer " + TOKEN)

def ask_ollama(messages):
    body = json.dumps({"model": MODEL, "stream": False,
        "messages": [{"role": "system", "content": SYSTEM}] + messages}).encode()
    req = urllib.request.Request(OLLAMA + "/api/chat", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["message"]["content"]

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass  # no logs, no telemetry
    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"ok": True, "bindings_sha256": BINDINGS_HASH,
                                    "model": MODEL, "telemetry": "none", "braid_head": BRAID.head[:16]})
        if self.path in ("/", "/line"):
            page = (HERE / "client.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers(); return self.wfile.write(page)
        return self._json(404, {"error": "not found"})
    def do_POST(self):
        if not authorized(self.headers.get("Authorization")):
            return self._json(401, {"error": "token required"})
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if self.path == "/chat":
            try:
                msgs = json.loads(raw or b"{}").get("messages", [])
                reply = ask_ollama(msgs); BRAID.append("continuity", "chat turn"); return self._json(200, {"reply": reply})
            except Exception as e:
                return self._json(502, {"error": f"local model unreachable: {e}"})
        if self.path == "/transcribe":
            if not WHISPER:
                return self._json(501, {"error": "no local whisper configured; type instead"})
            req = urllib.request.Request(WHISPER, data=raw,
                headers={"Content-Type": self.headers.get("Content-Type", "audio/webm")})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return self._json(200, json.loads(r.read()))
            except Exception as e:
                return self._json(502, {"error": f"local whisper unreachable: {e}"})
        return self._json(404, {"error": "not found"})

if __name__ == "__main__":
    if not TOKEN:
        raise SystemExit("Set SOVEREIGN_TOKEN first. The line is private or it is nothing.")
    print(f"Sovereign Private Line on http://{BIND}:{PORT}/line  bindings {BINDINGS_HASH[:12]}")
    ThreadingHTTPServer((BIND, PORT), Handler).serve_forever()
