import json, threading
import pytest
from persistence import CURRENT_SCHEMA_VERSION, RevisionConflictError, SnapshotIntegrityError, SnapshotStore, create_snapshot, migrate_payload

def sample(revision=1):
    return create_snapshot("room-alpha", {"mode":"consensus", "active_task":"verify"}, {"focus":"wisdom", "confidence":0.91}, participants=["builder","verifier"], event_sequence=17, verification_history=[{"claim":"round-trip","verdict":"pass"}], revision=revision, logical_clock=42)

def test_round_trip_preserves_room_and_sophia_state(tmp_path):
    store=SnapshotStore(tmp_path/"room.json"); original=sample(); digest=store.save(original); restored=store.load()
    assert restored == original and len(digest)==64
    assert restored["room"]["event_sequence"]==17 and restored["sophia"]["verification_history"][0]["verdict"]=="pass"

def test_atomic_write_creates_parent_and_no_temp_files(tmp_path):
    path=tmp_path/"nested"/"room.json"; SnapshotStore(path).save(sample())
    assert path.exists() and list(path.parent.glob("*.tmp"))==[]

def test_optimistic_revision_rejects_stale_writer(tmp_path):
    store=SnapshotStore(tmp_path/"room.json"); store.save(sample())
    with pytest.raises(RevisionConflictError): store.save(sample(2), expected_revision=0)
    assert store.load()["revision"]==1

def test_revision_must_advance(tmp_path):
    store=SnapshotStore(tmp_path/"room.json"); store.save(sample())
    with pytest.raises(RevisionConflictError): store.save(sample())

def test_checksum_detects_tampering(tmp_path):
    path=tmp_path/"room.json"; store=SnapshotStore(path); store.save(sample()); envelope=json.loads(path.read_text())
    envelope["payload"]["room"]["state"]["mode"]="tampered"; path.write_text(json.dumps(envelope))
    with pytest.raises(SnapshotIntegrityError, match="checksum"): store.load()

def test_v1_migration_is_deterministic_and_non_mutating():
    old={"schema_version":1,"room_id":"legacy","room_state":{"x":1},"participants":["one"],"event_sequence":8,"sophia_state":{"focus":"legacy"},"verification_history":[]}; new=migrate_payload(old)
    assert old["schema_version"]==1 and new["schema_version"]==CURRENT_SCHEMA_VERSION
    assert new["room"]["state"]=={"x":1} and new["sophia"]["state"]=={"focus":"legacy"} and new["metadata"]["logical_clock"]==0

def test_future_schema_rejected():
    with pytest.raises(ValueError, match="newer than supported"): migrate_payload({"schema_version":CURRENT_SCHEMA_VERSION+1})

def test_secret_fields_rejected(tmp_path):
    p=sample(); p["sophia"]["state"]["api_token"]="nope"
    with pytest.raises(ValueError, match="secret-like"): SnapshotStore(tmp_path/"room.json").save(p)

def test_nonfinite_values_rejected(tmp_path):
    p=sample(); p["room"]["state"]["measurement"]=float("nan")
    with pytest.raises(ValueError, match="non-finite"): SnapshotStore(tmp_path/"room.json").save(p)

def test_invalid_json_reported_as_integrity_failure(tmp_path):
    path=tmp_path/"room.json"; path.write_text("{broken")
    with pytest.raises(SnapshotIntegrityError, match="invalid JSON"): SnapshotStore(path).load()

def test_threaded_compare_and_swap_allows_exactly_one_writer(tmp_path):
    store=SnapshotStore(tmp_path/"room.json"); store.save(sample()); outcomes=[]
    def write():
        try: store.save(sample(2), expected_revision=1); outcomes.append("saved")
        except RevisionConflictError: outcomes.append("conflict")
    threads=[threading.Thread(target=write) for _ in range(2)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert sorted(outcomes)==["conflict","saved"] and store.load()["revision"]==2

def test_legacy_v1_snapshot_can_be_saved_and_restored(tmp_path):
    legacy={"schema_version":1,"room_id":"old-room","room_state":{"counter":3},"sophia_state":{"mode":"steady"}}
    store=SnapshotStore(tmp_path/"legacy.json"); store.save(legacy); restored=store.load()
    assert restored["schema_version"]==2 and restored["revision"]==1
    assert restored["room"]["state"]=={"counter":3} and restored["sophia"]["state"]=={"mode":"steady"}
    assert restored["snapshot_id"]==migrate_payload(legacy)["snapshot_id"]
