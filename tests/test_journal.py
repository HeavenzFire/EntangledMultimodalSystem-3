import base64
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

# Load this package directly so the tests do not trigger the repository's
# application-level src/__init__.py imports (Flask/web runtime dependencies).
JOURNAL_DIR = Path(__file__).resolve().parents[1] / "src" / "journal"
SPEC = importlib.util.spec_from_file_location(
    "hf_test_journal",
    JOURNAL_DIR / "__init__.py",
    submodule_search_locations=[str(JOURNAL_DIR)],
)
JOURNAL = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = JOURNAL
SPEC.loader.exec_module(JOURNAL)
ConsentError = JOURNAL.ConsentError
Journal = JOURNAL.Journal
JournalIntegrityError = JOURNAL.JournalIntegrityError
LocalWrappedKeyVault = JOURNAL.LocalWrappedKeyVault
RetractionError = JOURNAL.RetractionError


class MemoryVault:
    def __init__(self):
        self.values = {}
        self.destroyed = set()

    def add(self, key_id, plaintext):
        self.values[key_id] = plaintext.encode()

    def decrypt(self, key_id, envelope):
        if key_id in self.destroyed or key_id not in self.values:
            raise KeyError("key unavailable")
        return self.values[key_id]

    def destroy_key(self, key_id):
        self.values.pop(key_id, None)
        self.destroyed.add(key_id)
        return {"provider": "test-vault", "destroyed": True, "key_id": key_id}


def envelope(key_id):
    return {
        "algorithm": "AES-256-GCM", "key_id": key_id,
        "nonce": base64.b64encode(b"n" * 12).decode(),
        "ciphertext": base64.b64encode(b"c" * 32).decode(),
    }


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "journal.jsonl"
        self.vault = MemoryVault()
        self.journal = Journal(self.path, self.vault)
        self.consent = self.journal.grant_consent(
            "sophia", scopes={"reflection.write", "reflection.read", "reflection.export"},
            purpose="Private personal reflection",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_plaintext_is_never_written_and_hash_chain_verifies(self):
        self.vault.add("dek-1", "a private thought")
        entry = self.journal.record_reflection("sophia", self.consent, envelope("dek-1"))
        raw = self.path.read_text()
        self.assertNotIn("a private thought", raw)
        self.assertEqual(self.journal.list_reflections("sophia", self.consent)[0]["entry_id"], entry)
        self.assertTrue(self.journal.verify()["valid"])

    def test_consent_revocation_blocks_future_read_and_write(self):
        self.vault.add("dek-1", "secret")
        self.journal.record_reflection("sophia", self.consent, envelope("dek-1"))
        self.journal.revoke_consent("sophia", self.consent, "withdrawn")
        with self.assertRaises(ConsentError):
            self.journal.list_reflections("sophia", self.consent)
        with self.assertRaises(ConsentError):
            self.journal.record_reflection("sophia", self.consent, envelope("dek-2"))

    def test_two_person_retraction_crypto_erases_single_entry(self):
        self.vault.add("dek-1", "retract me")
        entry = self.journal.record_reflection("sophia", self.consent, envelope("dek-1"))
        request = self.journal.request_retraction("sophia", entry, "withdrawn by subject")
        with self.assertRaises(RetractionError):
            self.journal.review_retraction("sophia", request, decision="approve")
        self.journal.review_retraction("independent-reviewer", request, decision="approve")
        self.assertIn("dek-1", self.vault.destroyed)
        self.assertEqual(self.journal.list_reflections("sophia", self.consent), [])
        self.assertTrue(self.journal.verify()["valid"])

    def test_retraction_rejection_is_audited_and_not_completed(self):
        self.vault.add("dek-1", "keep for now")
        entry = self.journal.record_reflection("sophia", self.consent, envelope("dek-1"))
        request = self.journal.request_retraction("sophia", entry, "review request")
        self.journal.review_retraction("independent-reviewer", request, decision="reject")
        self.assertEqual(self.journal.list_reflections("sophia", self.consent)[0]["reflection"], "keep for now")

    def test_duplicate_dek_is_rejected(self):
        self.vault.add("dek-1", "one")
        self.journal.record_reflection("sophia", self.consent, envelope("dek-1"))
        with self.assertRaises(ValueError):
            self.journal.record_reflection("sophia", self.consent, envelope("dek-1"))

    def test_tampering_is_detected(self):
        self.journal._append("auditor", "test.event", {"x": 1})
        raw = self.path.read_text().replace('"x":1', '"x":2')
        self.path.write_text(raw)
        with self.assertRaises(JournalIntegrityError):
            self.journal.verify()

    def test_export_is_separately_consented(self):
        consent = self.journal.grant_consent(
            "sophia", scopes={"reflection.write"}, purpose="write only"
        )
        with self.assertRaises(ConsentError):
            self.journal.export_metadata("sophia", consent)

    def test_only_consent_owner_can_write_or_read(self):
        self.vault.add("dek-1", "private")
        with self.assertRaises(ConsentError):
            self.journal.record_reflection("intruder", self.consent, envelope("dek-1"))
        with self.assertRaises(ConsentError):
            self.journal.list_reflections("intruder", self.consent)

    def test_retraction_remains_available_after_consent_withdrawal(self):
        self.vault.add("dek-1", "withdrawn")
        entry = self.journal.record_reflection("sophia", self.consent, envelope("dek-1"))
        self.journal.revoke_consent("sophia", self.consent, "withdrawn")
        request = self.journal.request_retraction("sophia", entry, "erase after withdrawal")
        self.journal.review_retraction("reviewer", request, decision="approve")
        self.assertIn("dek-1", self.vault.destroyed)

    def test_local_wrapped_key_vault_encrypts_and_crypto_erases(self):
        vault_dir = Path(self.tmp.name) / "wrapped-keys"
        vault = LocalWrappedKeyVault(vault_dir, b"m" * 32)
        envelope_value = vault.create_envelope("AES-GCM protected thought")
        key_id = envelope_value["key_id"]
        self.assertEqual(
            vault.decrypt(key_id, envelope_value), b"AES-GCM protected thought"
        )
        receipt = vault.destroy_key(key_id)
        self.assertTrue(receipt["destroyed"])
        with self.assertRaises(KeyError):
            vault.decrypt(key_id, envelope_value)

    def test_expired_consent_is_rejected(self):
        with self.assertRaises(ValueError):
            self.journal.grant_consent(
                "sophia", scopes={"reflection.write"}, purpose="expired",
                expires_at="2000-01-01T00:00:00Z",
            )


if __name__ == "__main__":
    unittest.main()
