from concurrent.futures import ThreadPoolExecutor

import pytest

from swarm_ledger import (
    EVENT_SCHEMA, ZERO_HASH, EventConflictError, EventGapError,
    EventValidationError, SwarmEventLedger,
)


def test_append_and_replay_round_trip(tmp_path):
    with SwarmEventLedger(tmp_path / "ledger.db") as ledger:
        event = ledger.append("worker.started", {"worker": "builder"}, "node-a",
                              event_id="evt-1", occurred_at="2026-12-14T08:00:00Z")
        assert event["schema"] == EVENT_SCHEMA
        assert event["sequence"] == 1
        assert event["previous_hash"] == ZERO_HASH
        assert ledger.replay("node-a") == [event]
        assert ledger.verify() == {"valid": True, "sources": 1, "events": 1}


def test_duplicate_append_is_idempotent(tmp_path):
    with SwarmEventLedger(tmp_path / "ledger.db") as ledger:
        first = ledger.append("task.done", {"task": "t1"}, "node-a", event_id="evt-1",
                              occurred_at="2026-12-14T08:00:00Z")
        second = ledger.append("task.done", {"task": "t1"}, "node-a", event_id="evt-1",
                               occurred_at="2026-12-14T08:00:00Z")
        assert second == first
        assert len(ledger.replay("node-a")) == 1


def test_retry_without_timestamp_is_idempotent(tmp_path):
    with SwarmEventLedger(tmp_path / "ledger.db") as ledger:
        first = ledger.append("task.done", {"task": "t1"}, "node-a", event_id="evt-auto")
        second = ledger.append("task.done", {"task": "t1"}, "node-a", event_id="evt-auto")
        assert second == first
        assert len(ledger.replay("node-a")) == 1


def test_duplicate_id_with_changed_contents_is_rejected(tmp_path):
    with SwarmEventLedger(tmp_path / "ledger.db") as ledger:
        ledger.append("task.done", {"task": "t1"}, "node-a", event_id="evt-1",
                      occurred_at="2026-12-14T08:00:00Z")
        with pytest.raises(EventConflictError):
            ledger.append("task.done", {"task": "tampered"}, "node-a", event_id="evt-1",
                          occurred_at="2026-12-14T08:00:00Z")


def test_replication_is_idempotent_and_verifiable(tmp_path):
    with SwarmEventLedger(tmp_path / "origin.db") as origin, \
         SwarmEventLedger(tmp_path / "replica.db") as replica:
        first = origin.append("worker.ready", {"worker": "tester"}, "node-a",
                              event_id="evt-1", occurred_at="2026-12-14T08:00:00Z")
        second = origin.append("worker.ready", {"worker": "adversary"}, "node-a",
                               event_id="evt-2", occurred_at="2026-12-14T08:00:01Z")
        assert replica.ingest(first) == first
        assert replica.ingest(first) == first
        assert replica.ingest(second) == second
        assert replica.replay("node-a") == [first, second]
        assert replica.verify("node-a")["events"] == 2


def test_replication_rejects_gaps_and_forks(tmp_path):
    with SwarmEventLedger(tmp_path / "origin.db") as origin, \
         SwarmEventLedger(tmp_path / "replica.db") as replica:
        first = origin.append("worker.ready", {}, "node-a", event_id="evt-1",
                              occurred_at="2026-12-14T08:00:00Z")
        second = origin.append("worker.ready", {}, "node-a", event_id="evt-2",
                               occurred_at="2026-12-14T08:00:01Z")
        with pytest.raises(EventGapError):
            replica.ingest(second)
        replica.ingest(first)
        fork = dict(second)
        fork["event_id"] = "evt-fork"
        unsigned = {k: v for k, v in fork.items() if k != "event_hash"}
        import hashlib, json
        fork["event_hash"] = hashlib.sha256(
            json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False).encode()
        ).hexdigest()
        replica.ingest(second)
        with pytest.raises(EventConflictError):
            replica.ingest(fork)


def test_tampered_envelope_is_rejected(tmp_path):
    with SwarmEventLedger(tmp_path / "ledger.db") as ledger:
        event = ledger.append("task.done", {"ok": True}, "node-a", event_id="evt-1",
                              occurred_at="2026-12-14T08:00:00Z")
        event["payload"]["ok"] = False
        with pytest.raises(EventValidationError):
            ledger.ingest(event)


def test_restart_preserves_history(tmp_path):
    path = tmp_path / "ledger.db"
    first = SwarmEventLedger(path)
    event = first.append("worker.started", {}, "node-a", event_id="evt-1",
                         occurred_at="2026-12-14T08:00:00Z")
    first.close()
    with SwarmEventLedger(path) as reopened:
        assert reopened.replay("node-a") == [event]
        assert reopened.verify()["valid"] is True


def test_sources_have_independent_chains(tmp_path):
    with SwarmEventLedger(tmp_path / "ledger.db") as ledger:
        a = ledger.append("worker.started", {}, "node-a", event_id="a1",
                          occurred_at="2026-12-14T08:00:00Z")
        b = ledger.append("worker.started", {}, "node-b", event_id="b1",
                          occurred_at="2026-12-14T08:00:00Z")
        assert a["sequence"] == b["sequence"] == 1
        assert a["previous_hash"] == b["previous_hash"] == ZERO_HASH
        assert ledger.verify()["sources"] == 2


@pytest.mark.parametrize("payload", [None, [], "text", 3])
def test_payload_must_be_object(tmp_path, payload):
    with SwarmEventLedger(tmp_path / "ledger.db") as ledger:
        with pytest.raises(EventValidationError):
            ledger.append("task.done", payload, "node-a")


def test_timestamp_requires_timezone(tmp_path):
    with SwarmEventLedger(tmp_path / "ledger.db") as ledger:
        with pytest.raises(EventValidationError):
            ledger.append("task.done", {}, "node-a", occurred_at="2026-12-14T08:00:00")


def test_payload_size_limit_is_enforced(tmp_path):
    with SwarmEventLedger(tmp_path / "ledger.db") as ledger:
        with pytest.raises(EventValidationError):
            ledger.append("task.done", {"blob": "x" * (1024 * 1024 + 1)}, "node-a")


def test_ledger_refuses_to_extend_corrupt_history(tmp_path):
    with SwarmEventLedger(tmp_path / "ledger.db") as ledger:
        ledger.append("task.done", {"ok": True}, "node-a", event_id="evt-1",
                      occurred_at="2026-12-14T08:00:00Z")
        ledger._db.execute(
            "UPDATE swarm_events SET payload_json=? WHERE event_id=?",
            ('{"ok":false}', "evt-1"),
        )
        with pytest.raises(EventValidationError):
            ledger.append("task.done", {"ok": True}, "node-a", event_id="evt-2",
                          occurred_at="2026-12-14T08:00:01Z")


def test_concurrent_connections_serialize_source_sequences(tmp_path):
    database = tmp_path / "concurrent.db"
    ledgers = [SwarmEventLedger(database) for _ in range(4)]

    def write_batch(worker):
        for step in range(25):
            ledgers[worker].append(
                "worker.progress",
                {"worker": worker, "step": step},
                "shared-node",
                event_id=f"worker-{worker}-step-{step}",
            )

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(write_batch, range(4)))
        assert ledgers[0].verify("shared-node") == {
            "valid": True, "sources": 1, "events": 100
        }
    finally:
        for ledger in ledgers:
            ledger.close()
