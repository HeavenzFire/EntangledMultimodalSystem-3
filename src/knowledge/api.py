"""Minimal local WSGI query API for the HeavenzFire knowledge graph."""
from __future__ import annotations

import json
from urllib.parse import parse_qs

from .graph import KnowledgeGraph


class KnowledgeAPI:
    """Read-only query API. Mutations belong in trusted local application code."""

    def __init__(self, graph: KnowledgeGraph):
        self.graph = graph

    def __call__(self, environ, start_response):
        method = environ.get("REQUEST_METHOD", "GET").upper()
        path = environ.get("PATH_INFO", "/")
        params = parse_qs(environ.get("QUERY_STRING", ""))
        status, payload = "200 OK", {"service": "heavenzfire-knowledge", "schema_version": 1}
        try:
            if method != "GET":
                status, payload = "405 Method Not Allowed", {"error": "GET only"}
            elif path == "/health":
                payload = {"ok": True, "entities": len(self.graph.entities),
                           "assertions": len(self.graph.assertions)}
            elif path == "/resolve":
                payload = self.graph.resolve(params.get("q", [""])[0]).__dict__
            elif path == "/search":
                payload = {"results": self.graph.search(params.get("q", [""])[0])}
            elif path == "/contradictions":
                payload = {"results": self.graph.contradictions(params.get("subject", [None])[0])}
            elif path == "/query":
                entity_id = params.get("entity", [""])[0]
                depth = int(params.get("depth", ["1"])[0])
                payload = self.graph.query(entity_id, params.get("predicate", [None])[0], depth)
            else:
                status, payload = "404 Not Found", {"error": "not found"}
        except (ValueError, KeyError) as exc:
            status, payload = "400 Bad Request", {"error": str(exc)}
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        start_response(status, [("Content-Type", "application/json; charset=utf-8"),
                               ("Content-Length", str(len(body))),
                               ("Cache-Control", "no-store")])
        return [body]


def serve(graph: KnowledgeGraph, host: str = "127.0.0.1", port: int = 8765):
    """Run the API on loopback by default; callers must opt in to non-loopback binding."""
    from wsgiref.simple_server import make_server
    with make_server(host, port, KnowledgeAPI(graph)) as server:
        server.serve_forever()
