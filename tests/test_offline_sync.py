import copy
import json

import pytest

from heavenzfire_sync import EventValidationError, OfflineSyncStore


def test_round_trip_and_idempotent_import():
    with OfflineSyncStore() as source, OfflineSyncStore() as target:
        first = source.append("case-1", "device-a", "note.created", {"text": "offline"})
        source.append("case-1", "device-a", "note.updated", {"text": "synced"})
        envelope = source.export_envelope()

        result = target.import_envelope(envelope)
        assert result.imported == 2
        assert result.duplicates == 0
        assert target.events() == source.events()
        assert target.import_envelope(envelope).imported == 0
        assert target.import_envelope(envelope).duplicates == 2
        assert first["sequence"] == 1


def test_offline_branches_are_preserved_and_reported_as_conflict():
    with OfflineSyncStore() as origin, OfflineSyncStore() as peer_a, OfflineSyncStore() as peer_b:
        root = origin.append("family-7", "origin", "record.created", {"status": "open"})
        seed = origin.export_envelope()
        peer_a.import_envelope(seed)
        peer_b.import_envelope(seed)

        peer_a.append("family-7", "a", "record.note", {"text": "from A"})
        peer_b.append("family-7", "b", "record.note", {"text": "from B"})
        peer_a.import_envelope(peer_b.export_envelope())

        events = peer_a.events("family-7")
        assert len(events) == 3
        conflict = peer_a.conflicts()[0]
        assert conflict.aggregate_id == "family-7"
        assert conflict.predecessor_id == root["event_id"]
        assert len(conflict.event_ids) == 2


def test_tampered_payload_or_digest_is_rejected_atomically():
    with OfflineSyncStore() as source, OfflineSyncStore() as target:
        source.append("x", "a", "created", {"safe": True})
        envelope = source.export_envelope()
        bad = copy.deepcopy(envelope)
        bad["events"][0]["payload"]["safe"] = False
        with pytest.raises(EventValidationError):
            target.import_envelope(bad)
        assert target.events() == []


def test_missing_parent_rejects_whole_batch():
    with OfflineSyncStore() as source, OfflineSyncStore() as target:
        source.append("x", "a", "created", {})
        source.append("x", "a", "updated", {})
        envelope = source.export_envelope()
        envelope["events"] = envelope["events"][1:]
        unsigned = {"schema": envelope["schema"], "events": envelope["events"]}
        import hashlib
        envelope["digest"] = hashlib.sha256(
            json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        with pytest.raises(EventValidationError, match="missing predecessor"):
            target.import_envelope(envelope)
        assert target.events() == []


def test_import_order_does_not_matter():
    with OfflineSyncStore() as source, OfflineSyncStore() as target:
        source.append("x", "a", "one", {})
        source.append("x", "a", "two", {})
        envelope = source.export_envelope()
        envelope["events"].reverse()
        unsigned = {"schema": envelope["schema"], "events": envelope["events"]}
        import hashlib
        envelope["digest"] = hashlib.sha256(
            json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        result = target.import_envelope(envelope)
        assert result.imported == 2
        assert [e["sequence"] for e in target.events("x")] == [1, 2]


def test_append_is_blocked_until_conflict_is_reconciled():
    with OfflineSyncStore() as origin, OfflineSyncStore() as a, OfflineSyncStore() as b:
        origin.append("x", "origin", "created", {})
        seed = origin.export_envelope()
        a.import_envelope(seed)
        b.import_envelope(seed)
        a.append("x", "a", "edit", {"v": 1})
        b.append("x", "b", "edit", {"v": 2})
        a.import_envelope(b.export_envelope())
        with pytest.raises(EventValidationError, match="unresolved concurrent events"):
            a.append("x", "a", "edit", {"v": 3})
