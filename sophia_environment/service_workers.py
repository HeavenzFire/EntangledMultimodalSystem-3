"""Bounded local service-worker pool for Sophia.

Sixteen persistent, role-labelled worker threads. No shell, network, or platform
capability is exposed. Jobs are explicit JSON-safe copy/digest/validation tasks.
"""
from __future__ import annotations

import hashlib
import json
import queue
import threading
import uuid
from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass
from typing import Any

from .runtime import Gate, SOPHIA_OWNER, WORKER_SPECS


_STOP = object()
_ALLOWED_OPERATIONS = frozenset({"copy", "digest", "validate-json"})


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def _execute(operation: str, payload: Any) -> Any:
    if operation == "copy":
        encoded = _canonical_json(payload)
        return json.loads(encoded)
    if operation == "digest":
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    if operation == "validate-json":
        encoded = _canonical_json(payload)
        return {"valid": True, "bytes": len(encoded.encode("utf-8"))}
    raise ValueError(f"unsupported operation: {operation}")


@dataclass(frozen=True)
class WorkerResult:
    task_id: str
    worker_id: str
    role: str
    result: Any


@dataclass(frozen=True)
class CrossVerification:
    owner: str
    decision: Gate
    consensus: str
    worker_ids: tuple[str, ...]
    digest: str | None


@dataclass
class _Task:
    task_id: str
    operation: str
    payload: Any
    future: Future


class _Worker:
    def __init__(self, spec: Any, max_queue: int):
        self.spec = spec
        self.jobs: queue.Queue = queue.Queue(maxsize=max_queue)
        self.started = threading.Event()
        self.thread = threading.Thread(
            target=self._serve,
            name=f"sophia-{spec.worker_id}-{spec.specialty}",
            daemon=False,
        )
        self.accepting = True
        self.completed = 0
        self.failed = 0
        self.thread.start()
        if not self.started.wait(timeout=5):
            self.jobs.put(_STOP)
            self.thread.join(timeout=5)
            raise RuntimeError(f"worker did not start: {spec.worker_id}")

    def _serve(self) -> None:
        self.started.set()
        while True:
            item = self.jobs.get()
            try:
                if item is _STOP:
                    return
                if not item.future.set_running_or_notify_cancel():
                    continue
                try:
                    result = _execute(item.operation, item.payload)
                except Exception as exc:
                    self.failed += 1
                    item.future.set_exception(exc)
                else:
                    self.completed += 1
                    item.future.set_result(WorkerResult(
                        item.task_id, self.spec.worker_id, self.spec.specialty, result
                    ))
            finally:
                self.jobs.task_done()


class ServiceWorkerPool:
    """Sixteen owned workers with bounded queues and explicit task routing."""

    def __init__(self, *, owner: str = SOPHIA_OWNER, queue_capacity: int = 64):
        if owner != SOPHIA_OWNER:
            raise ValueError("worker-pool owner mismatch")
        if not isinstance(queue_capacity, int) or queue_capacity < 1:
            raise ValueError("queue_capacity must be a positive integer")
        if len(WORKER_SPECS) != 16:
            raise RuntimeError("Sophia worker roster must contain exactly 16 roles")
        self.owner = owner
        self._lock = threading.RLock()
        self._closed = False
        self._workers: dict[str, _Worker] = {}
        try:
            for spec in WORKER_SPECS:
                self._workers[spec.worker_id] = _Worker(spec, queue_capacity)
            thread_ids = [worker.thread.ident for worker in self._workers.values()]
            if len(set(thread_ids)) != 16:
                raise RuntimeError("worker startup did not produce 16 distinct threads")
        except Exception:
            self.close()
            raise

    @property
    def size(self) -> int:
        return len(self._workers)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "owner": self.owner,
                "workers_defined": len(WORKER_SPECS),
                "workers_started": sum(w.started.is_set() and w.thread.is_alive()
                                       for w in self._workers.values()),
                "workers_alive": sum(w.thread.is_alive() for w in self._workers.values()),
                "completed": sum(w.completed for w in self._workers.values()),
                "failed": sum(w.failed for w in self._workers.values()),
                "closed": self._closed,
                "network_enabled": False,
                "shell_enabled": False,
            }

    def submit(self, operation: str, payload: Any, *, worker_id: str) -> Future:
        if operation not in _ALLOWED_OPERATIONS:
            raise ValueError("unsupported service operation")
        # Snapshot JSON-safe input before queueing so callers cannot mutate a
        # pending task after submission and invalid payloads fail synchronously.
        safe_payload = json.loads(_canonical_json(payload))
        with self._lock:
            if self._closed:
                raise RuntimeError("worker pool is closed")
            worker = self._workers.get(worker_id)
            if worker is None:
                raise KeyError(f"unknown worker: {worker_id}")
            future: Future = Future()
            task = _Task(uuid.uuid4().hex, operation, safe_payload, future)
            try:
                worker.jobs.put_nowait(task)
            except queue.Full as exc:
                raise RuntimeError(f"worker queue is full: {worker_id}") from exc
            return future

    def run(self, operation: str, payload: Any, *, worker_id: str,
            timeout: float | None = 10) -> WorkerResult:
        return self.submit(operation, payload, worker_id=worker_id).result(timeout=timeout)

    def cross_verify(self, payload: Any, *, worker_ids: tuple[str, ...] =
                     ("mini-14", "mini-15", "mini-16")) -> CrossVerification:
        if len(worker_ids) != 3 or len(set(worker_ids)) != 3:
            raise ValueError("cross-verification requires three distinct workers")
        results = [
            self.run("digest", payload, worker_id=worker_id)
            for worker_id in worker_ids
        ]
        digests = [result.result for result in results]
        unanimous = len(set(digests)) == 1
        return CrossVerification(
            owner=self.owner,
            decision=Gate.ALLOW if unanimous else Gate.DENY,
            consensus="unanimous" if unanimous else "divergent",
            worker_ids=tuple(result.worker_id for result in results),
            digest=digests[0] if unanimous else None,
        )

    def copy_test_repeat(self, payload: Any, *, repeats: int = 2) -> dict[str, Any]:
        if not isinstance(repeats, int) or not 1 <= repeats <= 5:
            raise ValueError("repeats must be an integer within [1, 5]")
        copied = self.run("copy", payload, worker_id="mini-05").result
        validation = self.run("validate-json", copied, worker_id="mini-06").result
        checks = [
            self.cross_verify(copied, worker_ids=("mini-14", "mini-15", "mini-16"))
            for _ in range(repeats)
        ]
        passed = validation["valid"] and all(
            check.decision == Gate.ALLOW for check in checks
        )
        return {
            "owner": self.owner,
            "copied": True,
            "validation": validation,
            "repeats": len(checks),
            "quality_gate": Gate.ALLOW if passed else Gate.DENY,
            "checks": checks,
            "artifact": copied,
        }

    def close(self, *, timeout: float = 5) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            workers = list(self._workers.values())
            for worker in workers:
                worker.accepting = False
                worker.jobs.put(_STOP)
        for worker in workers:
            worker.thread.join(timeout=timeout)
        alive = [w.spec.worker_id for w in workers if w.thread.is_alive()]
        if alive:
            raise TimeoutError(f"workers did not stop: {', '.join(alive)}")

    def __enter__(self) -> "ServiceWorkerPool":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
