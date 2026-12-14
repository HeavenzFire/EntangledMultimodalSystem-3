import copy
import hashlib
import json
import sqlite3
import pytest
from heavenzfire.persistence import (
    EVENT_SCHEMA, ENVELOPE_SCHEMA, PersistenceError, SQLiteEventStore, _canonical
)

def reseal(envelope):
    body = {"schema": envelope["schema"], "events": envelope["events"]}
    envelope["digest"] = hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()
    return envelope

def test_restart_durability_and_shared_event_shape(tmp_path):
    path = tmp_path / "state" / "events.sqlite3"
    first = SQLiteEventStore(path)
    event = first.append("workspace-1", "device-a", "workspace.saved", {"name": "alpha"})
    second = SQLiteEventStore(path)
    assert second.events() == [event]
    assert set(event) == {"schema", "aggregate_id", "sequence", "predecessor_id",
                          "occurred_at", "actor_id", "kind", "payload", "event_id"}
    assert event["schema"] == EVENT_SCHEMA
    assert second.verify()["valid"] is True

def test_chain_order_and_deterministic_event_identity(tmp_path):
    store = SQLiteEventStore(tmp_path / "events.db")
    first = store.append("a", "device-a", "created", {"z": 1, "a": True})
    second = store.append("a", "device-a", "updated", {"ok": True})
    assert first["sequence"] == 1 and first["predecessor_id"] is None
    assert second["sequence"] == 2 and second["predecessor_id"] == first["event_id"]
    body = {k: v for k, v in first.items() if k != "event_id"}
    assert first["event_id"] == hashlib.sha256(_canonical(body).encode()).hexdigest()
    assert store.verify() == {"valid": True, "event_count": 2, "conflict_count": 0}

def test_envelope_round_trip_and_idempotent_import(tmp_path):
    source = SQLiteEventStore(tmp_path / "source.db")
    target = SQLiteEventStore(tmp_path / "target.db")
    source.append("case-1", "device-a", "created", {"status": "open"})
    source.append("case-1", "device-a", "updated", {"status": "closed"})
    envelope = source.export_envelope()
    assert envelope["schema"] == ENVELOPE_SCHEMA
    result = target.import_envelope(envelope)
    assert result["imported"] == 2 and result["duplicates"] == 0
    again = target.import_envelope(envelope)
    assert again["imported"] == 0 and again["duplicates"] == 2
    assert target.events() == source.events()

def test_concurrent_sibling_edits_remain_visible(tmp_path):
    origin = SQLiteEventStore(tmp_path / "origin.db")
    peer_a = SQLiteEventStore(tmp_path / "a.db")
    peer_b = SQLiteEventStore(tmp_path / "b.db")
    root = origin.append("family-7", "origin", "created", {"status": "open"})
    seed = origin.export_envelope()
    peer_a.import_envelope(seed)
    peer_b.import_envelope(seed)
    peer_a.append("family-7", "a", "note", {"text": "A"})
    peer_b.append("family-7", "b", "note", {"text": "B"})
    result = peer_a.import_envelope(peer_b.export_envelope())
    assert len(peer_a.events("family-7")) == 3
    assert len(result["conflicts"]) == 1
    assert result["conflicts"][0][0] == "family-7"
    assert result["conflicts"][0][1] == root["event_id"]
    with pytest.raises(PersistenceError, match="unresolved concurrent"):
        peer_a.append("family-7", "a", "note", {"text": "must wait"})
    assert peer_a.verify()["valid"] is True
    assert peer_a.verify()["conflict_count"] == 1

def test_out_of_order_envelope_import(tmp_path):
    source = SQLiteEventStore(tmp_path / "source.db")
    target = SQLiteEventStore(tmp_path / "target.db")
    source.append("x", "a", "one", {})
    source.append("x", "a", "two", {})
    envelope = source.export_envelope()
    envelope["events"].reverse()
    reseal(envelope)
    assert target.import_envelope(envelope)["imported"] == 2
    assert [e["sequence"] for e in target.events("x")] == [1, 2]

def test_tamper_detected(tmp_path):
    path = tmp_path / "events.db"
    store = SQLiteEventStore(path)
    store.append("workspace", "device", "saved", {"safe": True})
    with sqlite3.connect(path) as db:
        row = db.execute("SELECT event_json FROM events").fetchone()
        changed = json.loads(row[0])
        changed["payload"]["safe"] = False
        db.execute("UPDATE events SET event_json=?", (json.dumps(changed),))
    assert store.verify()["valid"] is False

def test_bad_envelope_is_rejected_atomically(tmp_path):
    source = SQLiteEventStore(tmp_path / "source.db")
    target = SQLiteEventStore(tmp_path / "target.db")
    source.append("x", "a", "created", {})
    envelope = copy.deepcopy(source.export_envelope())
    envelope["events"][0]["payload"]["tampered"] = True
    with pytest.raises(PersistenceError):
        target.import_envelope(envelope)
    assert target.events() == []

@pytest.mark.parametrize("aggregate,actor,kind,payload", [
    ("", "actor", "kind", {}), ("x", "", "kind", {}),
    ("x", "actor", "", {}), ("x", "actor", "kind", {"bad": float("nan")}),
])
def test_invalid_input_writes_nothing(tmp_path, aggregate, actor, kind, payload):
    store = SQLiteEventStore(tmp_path / "events.db")
    with pytest.raises(PersistenceError):
        store.append(aggregate, actor, kind, payload)
    assert store.events() == []
