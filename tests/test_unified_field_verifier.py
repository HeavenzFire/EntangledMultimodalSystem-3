"""Adversarial and regression tests for the UF-10 event verifier."""
import copy
import json
from pathlib import Path
import unittest
from uuid import uuid4

from unified_field.verifier import calculate_event_hash, verify_event, verify_stream


def make_event(sequence=1, previous_hash=None, counter=None):
    event = {
        "schema": "heavenzfire.event.v1",
        "event_id": str(uuid4()),
        "stream_id": "test-stream",
        "sequence": sequence,
        "logical_clock": {"node_id": "node-a", "counter": counter or sequence},
        "session_id": str(uuid4()),
        "producer": {
            "component_id": "uf10_verifier",
            "instance_id": "test-instance",
            "version": "1.0.0",
        },
        "type": "verifier.test.accepted",
        "aggregate": {"type": "test", "id": "aggregate-1", "revision": sequence},
        "correlation_id": str(uuid4()),
        "classification": "internal",
        "payload": {"ok": True},
    }
    if previous_hash is not None:
        event["previous_hash"] = previous_hash
    event["event_hash"] = calculate_event_hash(event)
    return event


class VerifierTests(unittest.TestCase):
    def test_accepts_valid_genesis(self):
        self.assertTrue(verify_event(make_event()).accepted)

    def test_accepts_valid_two_event_chain(self):
        first = make_event()
        second = make_event(sequence=2, previous_hash=first["event_hash"])
        result = verify_stream([first, second])
        self.assertTrue(result.accepted, result.errors)
        self.assertEqual(result.event_count, 2)
        self.assertEqual(result.head_hash, second["event_hash"])

    def test_matches_canonical_event_schema_top_level_contract(self):
        schema = json.loads(Path("contracts/event-envelope-v1.schema.json").read_text())
        from unified_field.verifier import (
            SCHEMA_ID, _TOP_LEVEL_OPTIONAL, _TOP_LEVEL_REQUIRED,
        )
        self.assertEqual(schema["properties"]["schema"]["const"], SCHEMA_ID)
        self.assertEqual(set(schema["required"]), _TOP_LEVEL_REQUIRED)
        self.assertEqual(set(schema["properties"]), _TOP_LEVEL_REQUIRED | _TOP_LEVEL_OPTIONAL)

    def test_rejects_non_string_object_keys(self):
        event = make_event()
        event[7] = "not-json-object-key"
        self.assertFalse(verify_event(event).accepted)

    def test_rejects_unhashable_classification_without_crashing(self):
        event = make_event()
        event["classification"] = ["internal"]
        event["event_hash"] = calculate_event_hash(event)
        result = verify_event(event)
        self.assertFalse(result.accepted)
        self.assertTrue(any("classification" in error for error in result.errors))

    def test_rejects_unknown_fields(self):
        event = make_event()
        event["unreviewed"] = True
        event["event_hash"] = calculate_event_hash(event)
        result = verify_event(event)
        self.assertFalse(result.accepted)
        self.assertTrue(any("unknown fields" in error for error in result.errors))

    def test_rejects_wrong_schema_version(self):
        event = make_event()
        event["schema"] = "heavenzfire.event.v2"
        event["event_hash"] = calculate_event_hash(event)
        self.assertFalse(verify_event(event).accepted)

    def test_rejects_boolean_sequence(self):
        event = make_event()
        event["sequence"] = True
        event["event_hash"] = calculate_event_hash(event)
        self.assertFalse(verify_event(event).accepted)

    def test_rejects_sequence_gap(self):
        first = make_event()
        third = make_event(sequence=3, previous_hash=first["event_hash"])
        result = verify_stream([first, third])
        self.assertFalse(result.accepted)
        self.assertTrue(any("contiguous" in error for error in result.errors))

    def test_rejects_mixed_stream_ids(self):
        first = make_event()
        second = make_event(sequence=2, previous_hash=first["event_hash"])
        second["stream_id"] = "different-stream"
        second["event_hash"] = calculate_event_hash(second)
        result = verify_stream([first, second])
        self.assertFalse(result.accepted)
        self.assertTrue(any("stream_id changed" in error for error in result.errors))

    def test_rejects_duplicate_event_id(self):
        first = make_event()
        second = make_event(sequence=2, previous_hash=first["event_hash"])
        second["event_id"] = first["event_id"]
        second["event_hash"] = calculate_event_hash(second)
        result = verify_stream([first, second])
        self.assertFalse(result.accepted)
        self.assertTrue(any("duplicate event_id" in error for error in result.errors))

    def test_rejects_tampered_payload(self):
        event = make_event()
        event["payload"]["ok"] = False
        self.assertFalse(verify_event(event).accepted)

    def test_rejects_broken_previous_hash(self):
        first = make_event()
        second = make_event(sequence=2, previous_hash="f" * 64)
        result = verify_stream([first, second])
        self.assertFalse(result.accepted)
        self.assertTrue(any("previous_hash" in error for error in result.errors))

    def test_rejects_non_monotonic_logical_clock(self):
        first = make_event()
        second = make_event(sequence=2, previous_hash=first["event_hash"], counter=1)
        result = verify_stream([first, second])
        self.assertFalse(result.accepted)
        self.assertTrue(any("logical clock" in error for error in result.errors))

    def test_rejects_malformed_evidence_digest(self):
        event = make_event()
        event["evidence_refs"] = [{"sha256": "not-a-digest", "media_type": "text/plain"}]
        event["event_hash"] = calculate_event_hash(event)
        self.assertFalse(verify_event(event).accepted)

    def test_rejects_non_object_payload(self):
        event = make_event()
        event["payload"] = ["not", "an", "object"]
        event["event_hash"] = calculate_event_hash(event)
        self.assertFalse(verify_event(event).accepted)

    def test_does_not_mutate_input(self):
        event = make_event()
        original = copy.deepcopy(event)
        verify_event(event)
        self.assertEqual(event, original)

    def test_empty_stream_is_valid_but_has_no_head(self):
        result = verify_stream([])
        self.assertTrue(result.accepted)
        self.assertEqual(result.event_count, 0)
        self.assertIsNone(result.head_hash)


if __name__ == "__main__":
    unittest.main()
