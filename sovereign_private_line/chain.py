#!/usr/bin/env python3
"""Braided continuity chain: three threads, one hash chain, local only.

Identity, Continuity, and Integrity events are braided into a single
append-only SHA-256 chain on Zachary's machine. Each link commits to the
previous link, so tampering with any earlier record breaks every later
hash. This is cryptographic chaining for his own record -- no coin, no
network, no telemetry, low power (one hash per event).
"""
import hashlib, json, pathlib, threading, time

THREADS = ("identity", "continuity", "integrity")

class Braid:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.lock = threading.Lock()
        self.head = "0" * 64
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.head = json.loads(line)["hash"]

    def append(self, thread, event):
        if thread not in THREADS:
            raise ValueError(f"thread must be one of {THREADS}")
        with self.lock:
            record = {"ts": time.time(), "thread": thread, "event": event,
                      "prev": self.head}
            record["hash"] = hashlib.sha256(
                json.dumps(record, sort_keys=True).encode()).hexdigest()
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            self.head = record["hash"]
            return record["hash"]

    def verify(self):
        prev, count = "0" * 64, 0
        if not self.path.exists():
            return True, 0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            expect = hashlib.sha256(json.dumps(
                {k: r[k] for k in ("ts", "thread", "event", "prev")},
                sort_keys=True).encode()).hexdigest()
            if r["prev"] != prev or r["hash"] != expect:
                return False, count
            prev, count = r["hash"], count + 1
        return True, count
