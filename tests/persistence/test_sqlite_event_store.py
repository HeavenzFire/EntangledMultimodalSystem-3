import json
import sqlite3
import uuid
import pytest
from heavenzfire.persistence import EVENT_SCHEMA, GENESIS_HASH, PersistenceError, SQLiteEventStore

def test_append_and_restart_round_trip(tmp_path):
    path = tmp_path / "state" / "events.sqlite3"
    first = SQLiteEventStore(path)
    event = first.append("workspace.saved", {"name": "alpha", "revision": 1})
    second = SQLiteEventStore(path)
    assert second.read_all() == [event]
    assert second.verify()["valid"] is True

def test_chain_links_and_canonical_payload(tmp_path):
    store = SQLiteEventStore(tmp_path / "events.db")
    a = store.append("a", {"z": 1, "a": [True, None]})
    b = store.append("b", {"ok": True})
    assert a["sequence"] == 1 and a["previous_hash"] == GENESIS_HASH
    assert b["sequence"] == 2 and b["previous_hash"] == a["event_hash"]
    assert store.verify() == {"valid": True, "checked": 2, "head_hash": b["event_hash"]}

def test_idempotent_retry_and_conflicting_reuse(tmp_path):
    store = SQLiteEventStore(tmp_path / "events.db")
    event_id = str(uuid.uuid4())
    original = store.append("task.completed", {"task": 7}, event_id)
    assert store.append("task.completed", {"task": 7}, event_id) == original
    with pytest.raises(PersistenceError):
        store.append("task.completed", {"task": 8}, event_id)
    assert len(store.read_all()) == 1

@pytest.mark.parametrize("event_type,payload,event_id", [
    ("", {}, None), ("valid", {"bad": float("nan")}, None), ("valid", {}, "not-a-uuid"),
])
def test_invalid_input_writes_nothing(tmp_path, event_type, payload, event_id):
    store = SQLiteEventStore(tmp_path / "events.db")
    with pytest.raises(PersistenceError):
        store.append(event_type, payload, event_id)
    assert store.read_all() == []

def test_tampering_is_detected(tmp_path):
    path = tmp_path / "events.db"
    store = SQLiteEventStore(path)
    store.append("workspace.saved", {"name": "original"})
    with sqlite3.connect(path) as db:
        db.execute("UPDATE events SET payload_json=? WHERE sequence=1",
                   (json.dumps({"name": "tampered"}),))
    result = store.verify()
    assert result["valid"] is False and result["reason"] == "event_hash_mismatch"

def test_schema_marker_is_versioned(tmp_path):
    event = SQLiteEventStore(tmp_path / "events.db").append("workspace.saved", {})
    assert event["schema"] == EVENT_SCHEMA
