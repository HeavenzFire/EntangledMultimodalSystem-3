# Copyright (c) 2026 Zachary Dakota Hulse. All rights reserved.
"""Regression tests for HeavenzFire UnifiedField privacy defaults."""
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from src.heavenzfire_privacy import (
    ConsentGrant, EgressRule, PrivacyDenied, PrivacyPolicy,
    decrypt_at_rest, encrypt_at_rest, redact, secure_delete,
)

class PrivacyPolicyTests(unittest.TestCase):
    def test_default_policy_is_offline_and_denies_egress(self):
        policy = PrivacyPolicy()
        self.assertTrue(policy.offline)
        with self.assertRaises(PrivacyDenied):
            policy.authorize_egress("https://sync.example", purpose="backup")

    def test_exact_allowlist_and_explicit_consent_are_required(self):
        now = datetime.now(timezone.utc)
        grant = ConsentGrant("c1", "local-user", "backup", "sync.example",
            ("documents",), now - timedelta(seconds=1),
            now + timedelta(minutes=5), True)
        policy = PrivacyPolicy(offline=False, egress_rules=(EgressRule("sync.example"),))
        self.assertTrue(policy.authorize_egress("https://sync.example/backup",
            purpose="backup", data_categories=("documents",), consent=grant, now=now))

    def test_wildcard_host_is_rejected(self):
        with self.assertRaises(ValueError):
            EgressRule("*.example.com")

    def test_unlisted_host_is_rejected(self):
        policy = PrivacyPolicy(offline=False, egress_rules=(EgressRule("sync.example"),))
        with self.assertRaises(PrivacyDenied):
            policy.authorize_egress("https://other.example/backup", purpose="backup")

    def test_credential_query_parameters_are_rejected(self):
        policy = PrivacyPolicy(offline=False, egress_rules=(EgressRule("sync.example"),))
        with self.assertRaises(PrivacyDenied):
            policy.authorize_egress("https://sync.example/export?api_key=secret",
                purpose="backup")

    def test_consent_does_not_transfer_between_purposes(self):
        now = datetime.now(timezone.utc)
        grant = ConsentGrant("c1", "user", "backup", "sync.example", ("documents",),
            now - timedelta(seconds=1), now + timedelta(minutes=1), True)
        policy = PrivacyPolicy(offline=False, egress_rules=(EgressRule("sync.example"),))
        with self.assertRaises(PrivacyDenied):
            policy.authorize_egress("https://sync.example/", purpose="analytics",
                data_categories=("documents",), consent=grant, now=now)

    def test_telemetry_is_never_authorized(self):
        policy = PrivacyPolicy(offline=False, telemetry_enabled=True,
            analytics_enabled=True, crash_upload_enabled=True,
            egress_rules=(EgressRule("sync.example"),))
        with self.assertRaises(PrivacyDenied):
            policy.authorize_egress("https://sync.example/", purpose="telemetry")

    def test_sensitive_fields_and_bearer_values_are_redacted(self):
        original = {"profile": {"api_key": "secret-value"}, "header": "Bearer abc.def"}
        clean = redact(original)
        self.assertEqual(clean["profile"]["api_key"], "[REDACTED]")
        self.assertEqual(clean["header"], "Bearer [REDACTED]")
        self.assertEqual(original["profile"]["api_key"], "secret-value")

    def test_aes_gcm_round_trip_and_tamper_detection(self):
        key = b"k" * 32
        encrypted = encrypt_at_rest(b"private local data", key)
        self.assertEqual(decrypt_at_rest(encrypted, key), b"private local data")
        tampered = encrypted[:-1] + bytes([encrypted[-1] ^ 1])
        with self.assertRaises(Exception):
            decrypt_at_rest(tampered, key)

    def test_delete_is_confined_to_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "erase.txt"
            target.write_text("local data", encoding="utf-8")
            self.assertTrue(secure_delete(target, allowed_root=root))
            outside = root.parent / (root.name + "-outside.txt")
            outside.write_text("keep", encoding="utf-8")
            try:
                with self.assertRaises(PrivacyDenied):
                    secure_delete(outside, allowed_root=root)
            finally:
                outside.unlink(missing_ok=True)

if __name__ == "__main__":
    unittest.main()
