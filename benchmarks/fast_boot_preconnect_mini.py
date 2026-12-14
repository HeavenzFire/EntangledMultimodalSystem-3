"""OPT#22 cold-first-request vs explicitly preconnected-first-request mini benchmark.

Attribution: Zachary Dakota Hulse — OPT#22.
Run: python benchmarks/fast_boot_preconnect_mini.py
Loopback results are diagnostic, not production internet-latency claims.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from http.client import HTTPConnection
from statistics import median
from threading import Thread
from time import perf_counter

from src.performance.connection_pool import ConnectionPool


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        body = b"fast-boot"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def cold_first_request(host, port):
    started = perf_counter()
    connection = HTTPConnection(host, port, timeout=3)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        payload = response.read()
        if response.status != 200 or payload != b"fast-boot":
            raise RuntimeError("cold request returned an unexpected response")
    finally:
        connection.close()
    return (perf_counter() - started) * 1000


def preconnected_first_request(url):
    with ConnectionPool(max_connections=1) as pool:
        warm_started = perf_counter()
        pool.preconnect(url)
        warm_ms = (perf_counter() - warm_started) * 1000
        request_started = perf_counter()
        status, _, payload = pool.request("GET", url)
        request_ms = (perf_counter() - request_started) * 1000
        if status != 200 or payload != b"fast-boot":
            raise RuntimeError("preconnected request returned an unexpected response")
        return warm_ms, request_ms, warm_ms + request_ms, pool.stats()


def main():
    repetitions = 25
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    url = f"http://{host}:{port}/"
    try:
        cold = [cold_first_request(host, port) for _ in range(repetitions)]
        warm = [preconnected_first_request(url) for _ in range(repetitions)]
        warm_setup = [item[0] for item in warm]
        warm_request = [item[1] for item in warm]
        warm_total = [item[2] for item in warm]
        final_stats = warm[-1][3]
        print({
            "repetitions": repetitions,
            "cold_first_request_median_ms": round(median(cold), 3),
            "preconnect_setup_median_ms": round(median(warm_setup), 3),
            "preconnected_first_request_median_ms": round(median(warm_request), 3),
            "preconnect_plus_request_median_ms": round(median(warm_total), 3),
            "last_run_created_connections": final_stats.created,
            "last_run_reused_connections": final_stats.reused,
            "note": "Loopback only; compare combined setup+request against cold before claiming total latency improvement.",
        })
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()
