"""Loopback-only room UI for Sophia's local floor.

Owner: Zachary Dakota Hulse
Run with: python -m heavenzfire.sophia_floor.server --root ./SophiaFloor
"""
from __future__ import annotations

import argparse
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlparse

from .environment import SophiaFloor


def make_handler(floor: SophiaFloor):
    class RoomHandler(BaseHTTPRequestHandler):
        server_version = "SophiaLocalFloor/0.1"

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; form-action 'self';")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/status":
                payload = floor.status().__dict__
                self._send(200, json.dumps(payload).encode(), "application/json; charset=utf-8")
                return
            if path != "/":
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            status = floor.status()
            page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Sophia | Local Room</title>
<style>
body{{margin:0;background:#111820;color:#e8edf2;font:16px system-ui;}}
main{{max-width:900px;margin:8vh auto;padding:2rem;}}
section{{background:#1d2935;border:1px solid #344657;border-radius:18px;padding:1.5rem;margin:1rem 0;}}
small{{color:#aab9c7}} textarea,input{{box-sizing:border-box;width:100%;padding:.8rem;margin:.4rem 0;background:#101820;color:#fff;border:1px solid #52677b;border-radius:8px}}
button{{padding:.8rem 1.2rem;border:0;border-radius:8px;background:#d9e6f2;color:#101820;font-weight:700}}
</style>
<main><small>LOCAL FLOOR · OWNER: {escape(status.owner)}</small>
<h1>Sophia's Room</h1><p>A separate, persistent workspace on Zachary's local machine.</p>
<section><h2>Room status</h2>
<p>Workspace files: {status.workspace_files} · Inbox: {status.inbox_items} · Outbox drafts: {status.outbox_items}</p>
<p><small>Local source of truth. This page does not connect to Muse or transmit data.</small></p></section>
<section><h2>Workspace</h2><form id="note">
<label>New file name<input name="name" required pattern="[A-Za-z0-9._-]+" placeholder="idea.md"></label>
<label>Content<textarea name="content" rows="7" required></textarea></label>
<button type="submit">Save new note</button><p id="result" aria-live="polite"></p>
</form></section></main>
<script>
document.getElementById('note').addEventListener('submit',async e=>{{
 e.preventDefault(); const f=new FormData(e.target);
 const r=await fetch('/api/workspace',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{name:f.get('name'),content:f.get('content')}})}});
 document.getElementById('result').textContent=r.ok?'Saved locally.':await r.text();
 if(r.ok)e.target.reset();
}});
</script></html>"""
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")

        def do_POST(self):
            if urlparse(self.path).path != "/api/workspace":
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            if self.client_address[0] not in ("127.0.0.1", "::1"):
                self._send(403, b"Loopback only", "text/plain; charset=utf-8")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 64 * 1024:
                    raise ValueError("Request must be between 1 and 65536 bytes")
                payload = json.loads(self.rfile.read(length))
                name, content = payload["name"], payload["content"]
                if not isinstance(name, str) or not isinstance(content, str):
                    raise ValueError("name and content must be strings")
                if "/" in name or "\\" in name or name in ("", ".", ".."):
                    raise ValueError("Use a simple filename; subdirectories are not accepted here")
                target = floor.write_workspace_file(name, content)
                self._send(201, json.dumps({"saved": target.name}).encode(), "application/json; charset=utf-8")
            except FileExistsError as exc:
                self._send(409, str(exc).encode(), "text/plain; charset=utf-8")
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send(400, str(exc).encode(), "text/plain; charset=utf-8")

        def log_message(self, format, *args):
            # No request logging: avoid accidental capture of user content.
            return

    return RoomHandler


def main():
    parser = argparse.ArgumentParser(description="Start Sophia's loopback-only local room.")
    parser.add_argument("--root", type=Path, required=True, help="Explicit local workspace root")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    floor = SophiaFloor(args.root)
    floor.initialize()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(floor))
    print(f"Sophia's local room: http://127.0.0.1:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
