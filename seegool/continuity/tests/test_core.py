"""W15 contract tests — Zachary Dakota Hulse."""

import unittest

from seegool_continuity.backup import build_manifest
from seegool_continuity.consensus import evaluate_consensus
from seegool_continuity.integrity import sha256_hex, verify_sha256
from seegool_continuity.migration import MigrationReport, authorize_migration
from seegool_continuity.models import Decision, WorkerVote
from seegool_continuity.restore import authorize_activation


def votes_for(decision=Decision.AFFIRM):
    return [
        WorkerVote(f"W{i:02d}", "p1", "v1", "digest-1", decision, "reviewed",
                   ("sha256:evidence",), "test-signature")
        for i in range(1, 16)
    ]


class TestW15(unittest.TestCase):
    def test_digest_round_trip(self):
        data = b"encrypted test payload"
        self.assertTrue(verify_sha256(data, sha256_hex(data)))
        self.assertFalse(verify_sha256(data, "0" * 64))

    def test_manifest_rejects_plaintext(self):
        with self.assertRaises(ValueError):
            build_manifest(snapshot_id="s", source_worker="W01", source_schema="1",
                           created_at="2026-12-15T00:00:00Z", encryption="none",
                           encrypted_payload=b"secret")

    def test_manifest_binds_encrypted_bytes(self):
        m = build_manifest(snapshot_id="s", source_worker="W01", source_schema="1",
                           created_at="2026-12-15T00:00:00Z", encryption="AEAD:test",
                           encrypted_payload=b"ciphertext")
        self.assertEqual(m.payload_digest, sha256_hex(b"ciphertext"))

    def test_consensus_requires_all_15(self):
        result = evaluate_consensus(votes_for()[:14], proposal_id="p1",
                                    proposal_version="v1", evidence_digest="digest-1", signature_verifier=lambda vote: vote.signature == "test-signature")
        self.assertEqual(result.decision, Decision.NEEDS_EVIDENCE)
        self.assertEqual(len(result.missing_workers), 1)

    def test_consensus_all_affirm(self):
        result = evaluate_consensus(votes_for(), proposal_id="p1",
                                    proposal_version="v1", evidence_digest="digest-1")
        self.assertEqual(result.decision, Decision.AFFIRM)

    def test_consensus_reject_wins(self):
        votes = votes_for()
        votes[-1] = WorkerVote("W15", "p1", "v1", "digest-1", Decision.REJECT,
                               "privacy-violation", (), "test-signature")
        self.assertEqual(evaluate_consensus(votes, proposal_id="p1",
                         proposal_version="v1", evidence_digest="digest-1", signature_verifier=lambda vote: vote.signature == "test-signature").decision,
                         Decision.REJECT)

    def test_consensus_mismatched_digest_abstains(self):
        votes = votes_for()
        votes[-1] = WorkerVote("W15", "p1", "v1", "different", Decision.AFFIRM,
                               "reviewed", (), "test-signature")
        self.assertEqual(evaluate_consensus(votes, proposal_id="p1",
                         proposal_version="v1", evidence_digest="digest-1").decision,
                         Decision.NEEDS_EVIDENCE)

    def test_restore_requires_validation_and_consent(self):
        with self.assertRaises(PermissionError):
            authorize_activation(validation_passed=True, user_authorized=False)
        with self.assertRaises(PermissionError):
            authorize_activation(validation_passed=False, user_authorized=True)
        authorize_activation(validation_passed=True, user_authorized=True)

    def test_migration_requires_loss_acknowledgement(self):
        report = MigrationReport("legacy", "W03", "map-v1", (), (), ("unknown",), True)
        with self.assertRaises(PermissionError):
            authorize_migration(report, user_authorized=True, loss_acknowledged=False)
        authorize_migration(report, user_authorized=True, loss_acknowledged=True)


if __name__ == "__main__":
    unittest.main()
