"""Loopback-only read API and static dashboard server."""

from __future__ import annotations

import argparse
import json
import os
from http.server import (
    BaseHTTPRequestHandler,
    SimpleHTTPRequestHandler,
    ThreadingHTTPServer,
)
from pathlib import Path
from typing import Any, Type
from urllib.parse import parse_qs, urlparse

from .ledger import EvidenceLedger

HERE = Path(__file__).resolve().parent.parent / "evidence-dashboard"


def handler_for(ledger: EvidenceLedger) -> Type[BaseHTTPRequestHandler]:
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(HERE / "ui"), **kwargs)

        def respond(self, value: Any, status: int = 200) -> None:
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode(
                "utf-8"
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)

            if parsed.path == "/api/health":
                return self.respond({"ok": True, "chain": ledger.verify_chain()})
            if parsed.path == "/api/components":
                return self.respond(
                    {
                        "components": ledger.components(),
                        "chain": ledger.verify_chain(),
                    }
                )
            if parsed.path == "/api/evidence":
                component = params.get("component_id", [None])[0]
                try:
                    limit = int(params.get("limit", ["500"])[0])
                except ValueError:
                    return self.respond(
                        {"error": "limit must be an integer"}, 400
                    )
                return self.respond(
                    {"evidence": ledger.list_evidence(component, limit)}
                )
            if parsed.path == "/api/history":
                component = params.get("component_id", [None])[0]
                if not component:
                    return self.respond({"error": "component_id is required"}, 400)
                return self.respond({"history": ledger.history(component)})
            return super().do_GET()

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Agent 29 evidence dashboard locally"
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("HF_EVIDENCE_DB", "data/evidence.sqlite3"),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("Loopback binding only.")

    ledger = EvidenceLedger(args.db)
    server = ThreadingHTTPServer((args.host, args.port), handler_for(ledger))
    print("Agent 29 Evidence Dashboard: " f"http://{args.host}:{args.port}")
    print(f"Evidence database: {Path(args.db).resolve()}")
    server.serve_forever()


if __name__ == "__main__":
    main()
