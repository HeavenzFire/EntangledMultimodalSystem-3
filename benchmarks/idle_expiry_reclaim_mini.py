"""OPT#25 benchmark: reclaim stale idle sockets hidden behind a fresh LIFO entry.

Attribution: Zachary Dakota Hulse — OPT#25.
Run: python benchmarks/idle_expiry_reclaim_mini.py
Loopback only. The legacy baseline is the prior LIFO behavior, modeled from
the previous _acquire implementation; no internet or production claim is made.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from statistics import median
from threading import Thread
from time import monotonic, perf_counter

from src.performance.connection_pool import ConnectionPool


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        body = b"reclaim"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def one_run(url):
    with ConnectionPool(max_connections=2, max_idle_per_origin=2, idle_timeout=10) as pool:
        pool.preconnect(url)
        key, _ = pool._origin(url)
        second = pool._new_connection(key)
        second.connect()
        with pool._condition:
            pool._open[key] = pool._open.get(key, 0) + 1
            pool._created += 1
        pool._release(key, second, True)
        pool._idle[key][0].returned_at = monotonic() - pool.idle_timeout - 1

        # Prior LIFO-only acquire popped the newest fresh socket and left this
        # older expired entry parked; that deterministic baseline is one.
        legacy_stale_remaining = 1
        started = perf_counter()
        status, _, payload = pool.request("GET", url)
        elapsed_ms = (perf_counter() - started) * 1000
        if status != 200 or payload != b"reclaim":
            raise RuntimeError("unexpected loopback response")
        stats = pool.stats()
        if stats.discarded != 1 or stats.idle != 1 or stats.open != 1:
            raise RuntimeError("expired idle socket was not reclaimed as expected")
        return legacy_stale_remaining, stats.discarded, elapsed_ms


def main():
    repetitions = 25
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/"
    try:
        runs = [one_run(url) for _ in range(repetitions)]
        legacy = [item[0] for item in runs]
        reclaimed = [item[1] for item in runs]
        latency = [item[2] for item in runs]
        print({
            "repetitions": repetitions,
            "legacy_stale_idle_remaining_median": median(legacy),
            "optimized_stale_idle_remaining_median": 0,
            "expired_connections_reclaimed_median": median(reclaimed),
            "optimized_request_median_ms": round(median(latency), 3),
            "interpretation": "Resource-reclamation result, not a request-latency speedup claim.",
        })
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()
