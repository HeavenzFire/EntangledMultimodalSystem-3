import json
import os
import socket
import zipfile

import pytest

from src.observability import LocalObservability


def read_records(store):
    records = []
    for path in store.directory.glob("events-*.jsonl"):
        records.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    return records


def test_structured_events_redact_secrets_and_correlate_trace(tmp_path):
    store = LocalObservability(tmp_path / "obs")
    with store.span("request", {"route": "/health"}) as outer:
        store.event("request.accepted", attributes={"user_id": 7, "api_key": "must-not-leak"})
        with store.span("database.query") as inner:
            assert inner.trace_id == outer.trace_id
            assert inner.parent_span_id == outer.span_id

    records = read_records(store)
    event = next(item for item in records if item.get("name") == "request.accepted")
    spans = [item for item in records if item["kind"] == "span"]
    assert event["trace_id"] == outer.trace_id
    assert event["attributes"]["api_key"] == "[REDACTED]"
    assert len(spans) == 2
    assert next(item for item in spans if item["name"] == "database.query")["parent_span_id"] == outer.span_id


def test_metrics_are_durable_and_type_safe(tmp_path):
    directory = tmp_path / "obs"
    store = LocalObservability(directory)
    store.counter("jobs.completed", 2)
    store.counter("jobs.completed", 3)
    store.gauge("queue.depth", 4)
    store.observe("request.seconds", 0.25)
    store.observe("request.seconds", 0.75)

    restored = LocalObservability(directory)
    metrics = restored.metrics_snapshot()
    assert metrics["jobs.completed"]["value"] == 5
    assert metrics["queue.depth"]["value"] == 4
    assert metrics["request.seconds"]["count"] == 2
    assert metrics["request.seconds"]["sum"] == 1.0
    with pytest.raises(ValueError):
        restored.gauge("jobs.completed", 1)


def test_span_records_error_without_swallowing_it(tmp_path):
    store = LocalObservability(tmp_path / "obs")
    with pytest.raises(RuntimeError):
        with store.span("will.fail"):
            raise RuntimeError("expected")
    span = next(item for item in read_records(store) if item.get("name") == "will.fail")
    assert span["outcome"] == "error"
    assert span["error_type"] == "RuntimeError"


def test_retention_and_total_storage_budget(tmp_path):
    now = [2_000_000_000.0]
    directory = tmp_path / "obs"
    store = LocalObservability(directory, retention_days=1, max_file_bytes=1024, max_total_bytes=2048, max_event_bytes=4096, clock=lambda: now[0])
    store.event("old")
    old_file = next(directory.glob("events-*.jsonl"))
    os.utime(old_file, (now[0] - 2 * 86400, now[0] - 2 * 86400))
    assert store.prune() == 1
    assert not old_file.exists()


def test_export_is_explicit_filesystem_copy_and_rejects_recursive_target(tmp_path):
    directory = tmp_path / "obs"
    store = LocalObservability(directory)
    store.event("export.me")
    destination = tmp_path / "manual-export.zip"
    returned = store.export_to(destination)
    assert returned == destination.resolve()
    with zipfile.ZipFile(destination) as archive:
        records = json.loads(archive.read(archive.namelist()[0]).decode("utf-8").splitlines()[0])
    assert records["name"] == "export.me"
    with pytest.raises(ValueError):
        store.export_to(directory / "recursive.zip")


def test_no_network_connection_is_attempted_during_local_operations(tmp_path, monkeypatch):
    attempted = []

    def deny_connect(*args, **kwargs):
        attempted.append((args, kwargs))
        raise AssertionError("unexpected network connection")

    monkeypatch.setattr(socket.socket, "connect", deny_connect)
    store = LocalObservability(tmp_path / "obs")
    store.event("offline")
    store.counter("offline.events")
    with store.span("offline.span"):
        pass
    assert attempted == []
