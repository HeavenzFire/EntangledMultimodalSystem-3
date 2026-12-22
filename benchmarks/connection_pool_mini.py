"""Mini benchmark: fresh HTTP connection per request vs pooled reuse.

Attribution: Zachary Dakota Hulse — OPT#21. Results are measurements, not claims.
Run: python benchmarks/connection_pool_mini.py
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

# Make repository-root imports deterministic when invoked as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from http.client import HTTPConnection
from statistics import median
from threading import Thread
from time import perf_counter

from src.performance.connection_pool import ConnectionPool


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        body = b"benchmark"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def sample_fresh(host, port, count):
    durations = []
    for _ in range(count):
        started = perf_counter()
        conn = HTTPConnection(host, port, timeout=3)
        try:
            conn.request("GET", "/")
            response = conn.getresponse()
            response.read()
            if response.status != 200:
                raise RuntimeError(f"unexpected status: {response.status}")
        finally:
            conn.close()
        durations.append((perf_counter() - started) * 1000)
    return durations


def sample_pooled(url, count):
    durations = []
    with ConnectionPool(max_connections=2) as pool:
        for _ in range(count):
            started = perf_counter()
            status, _, _ = pool.request("GET", url)
            if status != 200:
                raise RuntimeError(f"unexpected status: {status}")
            durations.append((perf_counter() - started) * 1000)
        stats = pool.stats()
    return durations, stats


def main():
    count = 40
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    url = f"http://{host}:{port}/"
    try:
        before = sample_fresh(host, port, count)
        after, stats = sample_pooled(url, count)
        print({
            "requests": count,
            "fresh_connection_median_ms": round(median(before), 3),
            "pooled_connection_median_ms": round(median(after), 3),
            "fresh_connection_total_ms": round(sum(before), 3),
            "pooled_connection_total_ms": round(sum(after), 3),
            "pool_created_connections": stats.created,
            "pool_reused_connections": stats.reused,
            "pool_discarded_connections": stats.discarded,
            "note": "Loopback microbenchmark; repeat on target workload before production claims.",
        })
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()
