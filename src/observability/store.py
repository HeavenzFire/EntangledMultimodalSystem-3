"""Durable, local-only structured logs, metrics, and trace spans.

The implementation uses only the Python standard library. It does not import
network libraries or register background exporters. Files are JSON Lines and
are created with owner-only permissions where the platform supports them.
"""
from __future__ import annotations

import contextvars
import json
import os
import threading
import time
import uuid
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple


_TRACE_CONTEXT: contextvars.ContextVar[Optional[Tuple[str, str, Optional[str]]]] = (
    contextvars.ContextVar("heavenzfire_trace_context", default=None)
)
_SENSITIVE_PARTS = ("password", "passwd", "secret", "token", "authorization", "api_key", "apikey", "credential")
_MAX_DEPTH = 8


def _safe_value(value: Any, depth: int = 0) -> Any:
    """Convert values to bounded JSON-safe data; never serialize arbitrary objects."""
    if depth > _MAX_DEPTH:
        return "[max-depth]"
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, str):
            return value[:4096]
        if isinstance(value, float) and (value != value or abs(value) == float("inf")):
            return str(value)
        return value
    if isinstance(value, Mapping):
        result = {}
        for key, item in list(value.items())[:100]:
            safe_key = str(key)[:128]
            lowered = safe_key.lower().replace("-", "_")
            result[safe_key] = "[REDACTED]" if any(part in lowered for part in _SENSITIVE_PARTS) else _safe_value(item, depth + 1)
        return result
    if isinstance(value, (list, tuple, set)):
        return [_safe_value(item, depth + 1) for item in list(value)[:100]]
    return "[unsupported:%s]" % type(value).__name__


@dataclass(frozen=True)
class Span:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str


class LocalObservability:
    """Thread-safe observability store whose only implicit sink is local disk."""

    def __init__(
        self,
        directory: Optional[os.PathLike] = None,
        retention_days: int = 14,
        max_file_bytes: int = 8 * 1024 * 1024,
        max_total_bytes: int = 64 * 1024 * 1024,
        max_event_bytes: int = 64 * 1024,
        clock=time.time,
    ) -> None:
        if retention_days < 1:
            raise ValueError("retention_days must be at least 1")
        if min(max_file_bytes, max_total_bytes, max_event_bytes) < 1024:
            raise ValueError("storage limits must be at least 1024 bytes")
        self.directory = Path(directory or Path.home() / ".local" / "share" / "heavenzfire" / "observability").expanduser().resolve()
        self.retention_days = int(retention_days)
        self.max_file_bytes = int(max_file_bytes)
        self.max_total_bytes = int(max_total_bytes)
        self.max_event_bytes = int(max_event_bytes)
        self._clock = clock
        self._lock = threading.RLock()
        self._metrics: Dict[str, Dict[str, Any]] = {}
        self.directory.mkdir(parents=True, exist_ok=True)
        self._chmod(self.directory, 0o700)
        self.prune()
        self._load_metrics()

    @staticmethod
    def _chmod(path: Path, mode: int) -> None:
        try:
            os.chmod(str(path), mode)
        except OSError:
            # Windows and some filesystems do not implement POSIX modes.
            pass

    def _now(self) -> float:
        return float(self._clock())

    def _timestamp(self) -> str:
        return datetime.fromtimestamp(self._now(), timezone.utc).isoformat()

    def _event_files(self):
        return sorted(self.directory.glob("events-*.jsonl"), key=lambda p: (p.stat().st_mtime, p.name))

    def _next_file(self) -> Path:
        day = datetime.fromtimestamp(self._now(), timezone.utc).strftime("%Y%m%d")
        sequence = 0
        while True:
            candidate = self.directory / ("events-%s-%03d.jsonl" % (day, sequence))
            if not candidate.exists() or candidate.stat().st_size < self.max_file_bytes:
                return candidate
            sequence += 1

    def _append(self, record: Mapping[str, Any]) -> None:
        encoded = json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8") + b"\n"
        if len(encoded) > self.max_event_bytes:
            raise ValueError("event exceeds max_event_bytes")
        if len(encoded) > self.max_total_bytes:
            raise ValueError("event exceeds max_total_bytes")
        with self._lock:
            target = self._next_file()
            descriptor = os.open(str(target), os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
            try:
                with os.fdopen(descriptor, "ab") as stream:
                    stream.write(encoded)
                    stream.flush()
            except Exception:
                # fdopen owns descriptor after successful construction.
                raise
            self._chmod(target, 0o600)
            self._enforce_total_limit(target)

    def _enforce_total_limit(self, current: Path) -> None:
        files = self._event_files()
        cutoff = self._now() - self.retention_days * 86400
        total = 0
        retained = []
        for path in files:
            try:
                size = path.stat().st_size
                if path != current and path.stat().st_mtime < cutoff:
                    path.unlink()
                    continue
                total += size
                retained.append(path)
            except OSError:
                continue
        for path in retained:
            if total <= self.max_total_bytes:
                break
            if path == current:
                continue
            try:
                size = path.stat().st_size
                path.unlink()
                total -= size
            except OSError:
                continue

    def _load_metrics(self) -> None:
        with self._lock:
            for path in self._event_files():
                try:
                    with path.open("r", encoding="utf-8") as stream:
                        for line in stream:
                            try:
                                record = json.loads(line)
                            except (ValueError, TypeError):
                                continue
                            if record.get("kind") == "metric":
                                self._apply_metric(record, persist=False)
                except OSError:
                    continue

    def _apply_metric(self, record: Mapping[str, Any], persist: bool) -> None:
        name = str(record["name"])
        metric_type = str(record["metric_type"])
        value = float(record["value"])
        current = self._metrics.setdefault(name, {"type": metric_type})
        if current["type"] != metric_type:
            raise ValueError("metric type cannot change for an existing name")
        if metric_type == "counter":
            current["value"] = float(current.get("value", 0.0)) + value
        elif metric_type == "gauge":
            current["value"] = value
        elif metric_type == "histogram":
            current["count"] = int(current.get("count", 0)) + 1
            current["sum"] = float(current.get("sum", 0.0)) + value
            current["min"] = min(float(current.get("min", value)), value)
            current["max"] = max(float(current.get("max", value)), value)
        else:
            raise ValueError("unsupported metric type")
        if persist:
            self._append(dict(record))

    def event(self, name: str, level: str = "INFO", attributes: Optional[Mapping[str, Any]] = None) -> str:
        """Persist one structured event and return its event identifier."""
        if not name or len(name) > 200:
            raise ValueError("event name must contain 1..200 characters")
        context = _TRACE_CONTEXT.get()
        event_id = uuid.uuid4().hex
        record = {
            "kind": "event",
            "event_id": event_id,
            "timestamp": self._timestamp(),
            "level": str(level).upper()[:16],
            "name": name,
            "attributes": _safe_value(attributes or {}),
            "trace_id": context[0] if context else None,
            "span_id": context[1] if context else None,
        }
        self._append(record)
        return event_id

    def counter(self, name: str, amount: float = 1.0, attributes: Optional[Mapping[str, Any]] = None) -> None:
        if amount < 0:
            raise ValueError("counter increments must be non-negative")
        self._record_metric(name, "counter", amount, attributes)

    def gauge(self, name: str, value: float, attributes: Optional[Mapping[str, Any]] = None) -> None:
        self._record_metric(name, "gauge", value, attributes)

    def observe(self, name: str, value: float, attributes: Optional[Mapping[str, Any]] = None) -> None:
        self._record_metric(name, "histogram", value, attributes)

    def _record_metric(self, name: str, metric_type: str, value: float, attributes: Optional[Mapping[str, Any]]) -> None:
        if not name or len(name) > 200:
            raise ValueError("metric name must contain 1..200 characters")
        numeric = float(value)
        if numeric != numeric or abs(numeric) == float("inf"):
            raise ValueError("metric values must be finite")
        record = {
            "kind": "metric",
            "timestamp": self._timestamp(),
            "metric_type": metric_type,
            "name": name,
            "value": numeric,
            "attributes": _safe_value(attributes or {}),
        }
        with self._lock:
            current = self._metrics.get(name)
            if current and current["type"] != metric_type:
                raise ValueError("metric type cannot change for an existing name")
            self._apply_metric(record, persist=True)

    def metrics_snapshot(self) -> Dict[str, Dict[str, Any]]:
        """Return a detached snapshot of persisted metric aggregates."""
        with self._lock:
            return json.loads(json.dumps(self._metrics))

    @contextmanager
    def span(self, name: str, attributes: Optional[Mapping[str, Any]] = None) -> Iterator[Span]:
        """Create a correlated span; nested spans inherit trace and parent IDs."""
        parent = _TRACE_CONTEXT.get()
        trace_id = parent[0] if parent else uuid.uuid4().hex
        parent_span_id = parent[1] if parent else None
        span_id = uuid.uuid4().hex[:16]
        span = Span(trace_id, span_id, parent_span_id, name)
        token = _TRACE_CONTEXT.set((trace_id, span_id, parent_span_id))
        started = self._now()
        outcome = "ok"
        error_type = None
        try:
            yield span
        except BaseException as exc:
            outcome = "error"
            error_type = type(exc).__name__
            raise
        finally:
            duration = max(0.0, self._now() - started)
            self._append({
                "kind": "span",
                "timestamp": self._timestamp(),
                "trace_id": trace_id,
                "span_id": span_id,
                "parent_span_id": parent_span_id,
                "name": name,
                "duration_seconds": duration,
                "outcome": outcome,
                "error_type": error_type,
                "attributes": _safe_value(attributes or {}),
            })
            self.observe("span.duration_seconds", duration, {"span": name, "outcome": outcome})
            _TRACE_CONTEXT.reset(token)

    def prune(self) -> int:
        """Delete expired event files and enforce the configured disk budget."""
        cutoff = self._now() - self.retention_days * 86400
        removed = 0
        with self._lock:
            for path in self._event_files():
                try:
                    if path.stat().st_mtime < cutoff:
                        path.unlink()
                        removed += 1
                except OSError:
                    continue
            files = self._event_files()
            total = sum(path.stat().st_size for path in files)
            for path in files:
                if total <= self.max_total_bytes:
                    break
                try:
                    size = path.stat().st_size
                    path.unlink()
                    total -= size
                    removed += 1
                except OSError:
                    continue
        return removed

    def export_to(self, destination: os.PathLike) -> Path:
        """Explicitly copy local JSONL records into a ZIP at the chosen destination.

        This method performs filesystem I/O only. It rejects paths inside the
        observability store to avoid recursively exporting its own output.
        """
        target = Path(destination).expanduser().resolve()
        if target == self.directory or self.directory in target.parents:
            raise ValueError("export destination must be outside the observability directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            files = self._event_files()
            with zipfile.ZipFile(str(target), "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for path in files:
                    archive.write(str(path), arcname=path.name)
        return target
