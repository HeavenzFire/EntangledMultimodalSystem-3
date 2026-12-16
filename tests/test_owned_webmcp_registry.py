# Copyright (c) Zachary Dakota Hulse. All rights reserved.
"""Security tests for the HeavenzFire UnifiedField owned WebMCP registry."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unifiedfield.webmcp_registry import Registry, RegistryError, schema_digest

class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "dep.bin").write_bytes(b"pinned dependency")
        self.registry = Registry(str(self.root), {"owner-key": "test-key"},
            {"authorization-security", "semantic-capability-map", "verification"},
            signature_verifier=lambda key, sig, payload: key == "test-key" and sig == "valid")
        schema = {"type": "object", "required": ["text"],
            "properties": {"text": {"type": "string"}}, "additionalProperties": False}
        self.manifest = {"tool_id": "example.echo", "version": "1.0.0",
            "owner": "Zachary Dakota Hulse",
            "provenance": {"source": "first-party", "repository": "HeavenzFire/EntangledMultimodalSystem-3"},
            "signer_key_id": "owner-key", "signature": "valid",
            "capability": {"semantic_id": "heavenzfire.text.echo"},
            "schema_version": "1.0.0", "schema": schema, "schema_sha256": schema_digest(schema),
            "permission_scopes": ["text:read"],
            "sandbox": {"network": False, "filesystem": "none", "cpu_ms": 1000, "memory_mb": 64},
            "dependencies": {"dep": {"path": "dep.bin", "sha256": hashlib.sha256(b"pinned dependency").hexdigest()}}}
    def tearDown(self):
        self.temp.cleanup()
    def test_registration_is_pending(self):
        self.assertEqual(self.registry.register(self.manifest), "pending")
        with self.assertRaises(RegistryError):
            self.registry.authorize_execution("example.echo", "1.0.0", "text:read", {"text": "hi"})
    def test_two_independent_approvals_authorize(self):
        self.registry.register(self.manifest)
        self.assertEqual(self.registry.record_verdict("example.echo", "1.0.0", "authorization-security", 1, "e1"), "pending")
        self.assertEqual(self.registry.record_verdict("example.echo", "1.0.0", "semantic-capability-map", 1, "e2"), "authorized")
        result = self.registry.authorize_execution("example.echo", "1.0.0", "text:read", {"text": "hello"})
        self.assertTrue(result["execution_permitted"])
        self.assertFalse(result["network_allowed"])
    def test_minus_one_quarantines(self):
        self.registry.register(self.manifest)
        self.assertEqual(self.registry.record_verdict("example.echo", "1.0.0", "verification", -1, "reject"), "quarantined")
        with self.assertRaises(RegistryError):
            self.registry.authorize_execution("example.echo", "1.0.0", "text:read", {"text": "hi"})
    def test_discovery_does_not_authorize(self):
        self.registry.register(self.manifest)
        self.assertEqual(self.registry._load_state("example.echo", "1.0.0")["approvals"], {})
    def test_bad_signature_rejected(self):
        bad = dict(self.manifest, signature="tampered")
        with self.assertRaises(RegistryError):
            self.registry.register(bad)
    def test_schema_tampering_rejected(self):
        bad = dict(self.manifest, schema={"type": "object"})
        with self.assertRaises(RegistryError):
            self.registry.register(bad)
    def test_scope_escalation_rejected(self):
        self.registry.register(self.manifest)
        self.registry.record_verdict("example.echo", "1.0.0", "authorization-security", 1, "e1")
        self.registry.record_verdict("example.echo", "1.0.0", "verification", 1, "e2")
        with self.assertRaises(RegistryError):
            self.registry.authorize_execution("example.echo", "1.0.0", "filesystem:write", {"text": "hi"})
    def test_revocation_blocks_execution(self):
        self.registry.register(self.manifest)
        self.registry.revoke("example.echo", "1.0.0", "owner revoked")
        with self.assertRaises(RegistryError):
            self.registry.authorize_execution("example.echo", "1.0.0", "text:read", {"text": "hi"})
    def test_dependency_hash_mismatch_rejected(self):
        (self.root / "dep.bin").write_bytes(b"tampered")
        with self.assertRaises(RegistryError):
            self.registry.register(self.manifest)

if __name__ == "__main__":
    unittest.main()
