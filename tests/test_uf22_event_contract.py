"""Standard-library contract tests for the shared heavenzfire.event.v1 envelope."""
import json
import re
import unittest
from datetime import datetime
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "heavenzfire.event.v1.schema.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

ALLOWED_ROLES = {"builder", "tester", "adversary", "documenter", "human_owner", "legal_reviewer", "system"}
EVENT_TYPES = {
    "proposal.created", "evidence.added", "claim.linked", "draft.versioned",
    "review.completed", "risk.accepted", "gate.blocked", "gate.passed",
    "release.authorized", "correction.supersedes",
}

def validate_event(event):
    required = {"event_id", "schema", "occurred_at", "actor_role", "workstream", "event_type", "artifact"}
    if not isinstance(event, dict) or not required.issubset(event):
        return False
    if set(event) - set(SCHEMA["properties"]):
        return False
    if event["schema"] != "heavenzfire.event.v1":
        return False
    if not isinstance(event["event_id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,159}", event["event_id"]):
        return False
    if not isinstance(event["actor_role"], str) or event["actor_role"] not in ALLOWED_ROLES:
        return False
    if not isinstance(event["workstream"], str) or not re.fullmatch(r"UF-[0-9]{2}", event["workstream"]):
        return False
    if not isinstance(event["event_type"], str) or event["event_type"] not in EVENT_TYPES:
        return False
    try:
        stamp = event["occurred_at"].replace("Z", "+00:00")
        parsed = datetime.fromisoformat(stamp)
        if parsed.tzinfo is None:
            return False
    except (AttributeError, TypeError, ValueError):
        return False
    artifact = event["artifact"]
    if not isinstance(artifact, dict) or set(artifact) - {"artifact_id", "kind", "version", "uri"}:
        return False
    if not all(isinstance(artifact.get(k), str) and artifact[k] for k in ("artifact_id", "kind")):
        return False
    if "evidence_refs" in event:
        refs = event["evidence_refs"]
        if not isinstance(refs, list) or not all(isinstance(x, str) and x for x in refs):
            return False
        if len(refs) != len(set(refs)):
            return False
    if "content_sha256" in event and not re.fullmatch(r"[a-fA-F0-9]{64}", event["content_sha256"]):
        return False
    return True


class TestUF22EventContract(unittest.TestCase):
    def setUp(self):
        self.valid = {
            "event_id": "uf22:proposal:001",
            "schema": "heavenzfire.event.v1",
            "occurred_at": "2026-12-14T08:00:00Z",
            "actor_role": "builder",
            "workstream": "UF-22",
            "event_type": "proposal.created",
            "artifact": {"artifact_id": "uf22-proposal-001", "kind": "legislative-proposal", "version": "0.1.0"},
            "evidence_refs": [],
        }

    def test_schema_declares_draft_2020_12(self):
        self.assertEqual(SCHEMA["$schema"], "https://json-schema.org/draft/2020-12/schema")

    def test_valid_event_passes(self):
        self.assertTrue(validate_event(self.valid))

    def test_missing_required_field_fails(self):
        candidate = dict(self.valid)
        candidate.pop("actor_role")
        self.assertFalse(validate_event(candidate))

    def test_unknown_event_type_fails(self):
        candidate = dict(self.valid, event_type="law.magically.approved")
        self.assertFalse(validate_event(candidate))

    def test_timezone_naive_timestamp_fails(self):
        candidate = dict(self.valid, occurred_at="2026-12-14T08:00:00")
        self.assertFalse(validate_event(candidate))

    def test_invalid_workstream_fails(self):
        candidate = dict(self.valid, workstream="UF-22/other")
        self.assertFalse(validate_event(candidate))

    def test_duplicate_evidence_refs_fail(self):
        candidate = dict(self.valid, evidence_refs=["src-1", "src-1"])
        self.assertFalse(validate_event(candidate))

    def test_unknown_top_level_field_fails(self):
        candidate = dict(self.valid, child_name="must-not-be-here")
        self.assertFalse(validate_event(candidate))

    def test_unhashable_evidence_reference_fails_cleanly(self):
        candidate = dict(self.valid, evidence_refs=[{"id": "unexpected"}])
        self.assertFalse(validate_event(candidate))

    def test_non_string_role_fails_cleanly(self):
        candidate = dict(self.valid, actor_role=[])
        self.assertFalse(validate_event(candidate))

    def test_invalid_integrity_hash_fails(self):
        candidate = dict(self.valid, content_sha256="not-a-hash")
        self.assertFalse(validate_event(candidate))


if __name__ == "__main__":
    unittest.main()
