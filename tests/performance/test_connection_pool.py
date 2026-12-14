"""Acceptance tests for OPT#21–OPT#25 connection pooling.

Attribution: Zachary Dakota Hulse — HeavenzFire Services / UnifiedField.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from time import monotonic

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
    assert pool.request("GET", server + "/")[0] == 200
    pool.close()
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        pool.request("GET", server + "/after-close")


def test_connection_limit_and_idle_limit_are_validated():
    with pytest.raises(ValueError):
        ConnectionPool(max_connections=0)
    with pytest.raises(ValueError):
        ConnectionPool(max_connections=1, max_idle_per_origin=2)


def test_preconnect_warms_socket_without_sending_http_request(server):
    with ConnectionPool(max_connections=2) as pool:
        pool.preconnect(server + "/warm")
        warmed = pool.stats()
        assert warmed.created == 1
        assert warmed.requests == 0
        assert warmed.idle == 1

        status, _, payload = pool.request("GET", server + "/first")
        after = pool.stats()
        assert status == 200
        assert payload == b"ok:/first"
        assert after.created == 1
        assert after.reused == 1
        assert after.requests == 1


def test_preconnect_validates_url_before_opening_socket():
    with ConnectionPool() as pool:
        for url in ("", "ftp://example.com", "http://user:pass@example.com"):
            with pytest.raises(ValueError):
                pool.preconnect(url)
        assert pool.stats().created == 0
        assert pool.stats().requests == 0


def test_preconnect_respects_zero_idle_capacity(server):
    with ConnectionPool(max_connections=1, max_idle_per_origin=0) as pool:
        pool.preconnect(server)
        stats = pool.stats()
        assert stats.created == 1
        assert stats.idle == 0
        assert stats.open == 0


def test_preconnect_is_idempotent_for_an_already_warm_origin(server):
    with ConnectionPool(max_connections=1) as pool:
        pool.preconnect(server)
        pool.preconnect(server)
        status, _, _ = pool.request("GET", server + "/")
        stats = pool.stats()
        assert status == 200
        assert stats.created == 1
        assert stats.requests == 1
        assert stats.reused == 2


def test_acquire_reclaims_expired_entries_behind_a_fresh_lifo_entry(server):
    with ConnectionPool(max_connections=2, max_idle_per_origin=2, idle_timeout=10) as pool:
        pool.preconnect(server)
        key, _ = pool._origin(server)

        # Seed a second, newer idle connection to reproduce the buried-stale
        # case deterministically without relying on wall-clock sleeps.
        second = pool._new_connection(key)
        second.connect()
        with pool._condition:
            pool._open[key] = pool._open.get(key, 0) + 1
            pool._created += 1
        pool._release(key, second, True)
        pool._idle[key][0].returned_at = monotonic() - pool.idle_timeout - 1

        status, _, payload = pool.request("GET", server + "/reclaim")
        stats = pool.stats()

        assert status == 200
        assert payload == b"ok:/reclaim"
        assert stats.created == 2
        assert stats.reused == 1
        assert stats.discarded == 1
        assert stats.requests == 1
        assert stats.idle == 1
        assert stats.open == 1
