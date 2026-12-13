"""Deterministic schema migrations for persisted room snapshots."""
from copy import deepcopy
import hashlib
import json
from typing import Any, Dict

CURRENT_SCHEMA_VERSION = 2

class MigrationError(ValueError):
    """A snapshot cannot be migrated safely."""

def migrate_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise MigrationError("snapshot payload must be an object")
    result = deepcopy(payload)
    version = result.get("schema_version", 1)
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise MigrationError("schema_version must be a positive integer")
    if version > CURRENT_SCHEMA_VERSION:
        raise MigrationError("snapshot schema %s is newer than supported schema %s" % (version, CURRENT_SCHEMA_VERSION))
    while version < CURRENT_SCHEMA_VERSION:
        if version == 1:
            if "room" not in result:
                result["room"] = {"room_id": result.pop("room_id", "default"), "state": result.pop("room_state", {}), "participants": result.pop("participants", []), "event_sequence": result.pop("event_sequence", 0)}
            if "sophia" not in result:
                result["sophia"] = {"agent_id": "Sophia", "state": result.pop("sophia_state", {}), "verification_history": result.pop("verification_history", [])}
            result.setdefault("metadata", {"logical_clock": 0, "parent_snapshot_sha256": None})
            legacy_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            result.setdefault("snapshot_id", "migrated-v1-" + hashlib.sha256(legacy_bytes).hexdigest()[:24])
            result.setdefault("created_at", "1970-01-01T00:00:00+00:00")
            result.setdefault("revision", 1)
            result["schema_version"] = 2
            version = 2
        else:
            raise MigrationError("no migration path from schema %s" % version)
    return result
