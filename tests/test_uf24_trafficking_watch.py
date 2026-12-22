"""Adversarial tests for UF-24's privacy and workflow invariants."""
import json
import os
import tempfile
import unittest

from src.heavenzfire.trafficking_watch import (
    HashChainJsonlLedger,
    LedgerError,
    SafeguardingError,
    TraffickingWatch,
)


ACTOR = "actor_12345678"
EVIDENCE = "evr_12345678"


class MemoryLedger:
    def __init__(self):
        self.events = []

    def append(self, event_type, case_id, actor_ref, payload):
        event = {
            "schema": "heavenzfire.event.v1",
            "event_type": event_type,
            "case_id": case_id,
            "actor_ref": actor_ref,
            "payload": dict(payload),
        }
        self.events.append(event)
        return event


class TraffickingWatchTests(unittest.TestCase):
    def setUp(self):
        self.ledger = MemoryLedger()
        self.watch = TraffickingWatch(
            self.ledger,
            authorizer=lambda actor, role, action: (
                actor == ACTOR and role in {
                    "trained_intake_worker", "safeguarding_supervisor",
                    "safeguarding_auditor"
                }
            ),
        )

    def create_case(self):
        return self.watch.intake(
            role="trained_intake_worker",
            actor_ref=ACTOR,
            signal_type="coercion_concern",
            urgency="urgent",
            source="trusted_partner",
            evidence_refs=[EVIDENCE],
        )

    def test_intake_records_only_allowlisted_nonidentifying_metadata(self):
        self.create_case()
        payload = self.ledger.events[0]["payload"]
        self.assertEqual(set(payload), {
            "signal_type", "urgency", "source", "evidence_refs", "status"
        })
        self.assertNotIn("name", payload)
        self.assertNotIn("location", payload)
        self.assertEqual(payload["evidence_refs"], [EVIDENCE])

    def test_missing_trusted_authorizer_denies_even_known_roles(self):
        unconfigured = TraffickingWatch(MemoryLedger())
        with self.assertRaises(SafeguardingError):
            unconfigured.intake(
                role="trained_intake_worker", actor_ref=ACTOR,
                signal_type="coercion_concern", urgency="urgent",
                source="unknown",
            )

    def test_deny_by_default_for_public_or_unknown_roles(self):
        with self.assertRaises(SafeguardingError):
            self.watch.intake(
                role="public", actor_ref=ACTOR,
                signal_type="coercion_concern", urgency="urgent",
                source="unknown",
            )

    def test_free_text_personal_data_is_rejected_by_signature(self):
        with self.assertRaises(TypeError):
            self.watch.intake(
                role="trained_intake_worker", actor_ref=ACTOR,
                signal_type="coercion_concern", urgency="urgent",
                source="unknown", name="Child Name",
            )

    def test_evidence_must_be_opaque_reference_not_url_or_path(self):
        with self.assertRaises(SafeguardingError):
            self.watch.intake(
                role="trained_intake_worker", actor_ref=ACTOR,
                signal_type="coercion_concern", urgency="urgent",
                source="unknown", evidence_refs=["https://example.test/private"],
            )

    def test_only_supervisor_can_review(self):
        case_id = self.create_case()
        with self.assertRaises(SafeguardingError):
            self.watch.review(
                role="trained_intake_worker", actor_ref=ACTOR,
                case_id=case_id, decision="accept_for_human_followup",
            )

    def test_referral_requires_human_acceptance_and_is_not_automatic(self):
        case_id = self.create_case()
        with self.assertRaises(SafeguardingError):
            self.watch.record_referral(
                role="safeguarding_supervisor", actor_ref=ACTOR,
                case_id=case_id, route="local_child_protection",
            )
        self.watch.review(
            role="safeguarding_supervisor", actor_ref=ACTOR,
            case_id=case_id, decision="accept_for_human_followup",
        )
        self.assertEqual(self.watch.record_referral(
            role="safeguarding_supervisor", actor_ref=ACTOR,
            case_id=case_id, route="local_child_protection",
        ), "referred")

    def test_auditor_is_read_only(self):
        case_id = self.create_case()
        with self.assertRaises(SafeguardingError):
            self.watch.review(
                role="safeguarding_auditor", actor_ref=ACTOR,
                case_id=case_id, decision="accept_for_human_followup",
            )
        self.assertEqual(self.watch.status(
            role="safeguarding_auditor", actor_ref=ACTOR, case_id=case_id
        ), "pending_review")


class LedgerTests(unittest.TestCase):
    def test_hash_chain_round_trip_and_permissions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "events.jsonl")
            ledger = HashChainJsonlLedger(path)
            case_id = "case_" + ("a" * 32)
            ledger.append("uf24.signal_received", case_id, ACTOR, {
                "signal_type": "coercion_concern",
                "urgency": "urgent",
                "source": "unknown",
                "evidence_refs": [],
                "status": "pending_review",
            })
            ledger.append("uf24.human_reviewed", case_id, ACTOR, {"decision": "duplicate"})
            self.assertTrue(ledger.verify())
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            events = [json.loads(line) for line in open(path, encoding="utf-8")]
            self.assertEqual(events[1]["previous_hash"], events[0]["event_hash"])


    def test_ledger_rejects_unapproved_payload_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = HashChainJsonlLedger(os.path.join(directory, "events.jsonl"))
            with self.assertRaises(SafeguardingError):
                ledger.append(
                    "uf24.signal_received", "case_" + ("c" * 32), ACTOR,
                    {
                        "signal_type": "coercion_concern",
                        "urgency": "urgent",
                        "source": "unknown",
                        "evidence_refs": [],
                        "status": "pending_review",
                        "child_name": "private",
                    },
                )

    def test_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "events.jsonl")
            ledger = HashChainJsonlLedger(path)
            ledger.append("uf24.signal_received", "case_" + ("b" * 32), ACTOR, {
                "signal_type": "coercion_concern",
                "urgency": "urgent",
                "source": "unknown",
                "evidence_refs": [],
                "status": "pending_review",
            })
            with open(path, "r+", encoding="utf-8") as stream:
                event = json.loads(stream.readline())
                event["payload"]["urgency"] = "low"
                stream.seek(0)
                stream.write(json.dumps(event) + "\n")
                stream.truncate()
            with self.assertRaises(LedgerError):
                ledger.verify()


if __name__ == "__main__":
    unittest.main()
