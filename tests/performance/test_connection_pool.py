"""Acceptance tests for OPT#21 connection pooling.

Attribution: Zachary Dakota Hulse — HeavenzFire Services / UnifiedField.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from src.performance.connection_pool import ConnectionPool


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    requests_seen = 0

    def do_GET(self):
        type(self).requests_seen += 1
        payload = b"ok:" + self.path.encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


@pytest.fixture
def server():
    Handler.requests_seen = 0
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_reuses_connection_after_consuming_response(server):
    with ConnectionPool(max_connections=2) as pool:
        first = pool.request("GET", server + "/one")
        second = pool.request("GET", server + "/two")
        assert first[0] == second[0] == 200
        assert first[2] == b"ok:/one"
        assert second[2] == b"ok:/two"
        stats = pool.stats()
        assert stats.requests == 2
        assert stats.created == 1
        assert stats.reused == 1
        assert stats.idle == 1


def test_rejects_invalid_urls_before_opening_socket():
    with ConnectionPool() as pool:
        for url in ("", "ftp://example.com", "http://user:pass@example.com"):
            with pytest.raises(ValueError):
                pool.request("GET", url)
        assert pool.stats().created == 0
        assert pool.stats().requests == 0


def test_pool_close_is_idempotent_and_prevents_new_requests(server):
    pool = ConnectionPool()
    assert pool.request("GET", server + "/") [0] == 200
    pool.close()
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        pool.request("GET", server + "/after-close")


def test_connection_limit_and_idle_limit_are_validated():
    with pytest.raises(ValueError):
        ConnectionPool(max_connections=0)
    with pytest.raises(ValueError):
        ConnectionPool(max_connections=1, max_idle_per_origin=2)
