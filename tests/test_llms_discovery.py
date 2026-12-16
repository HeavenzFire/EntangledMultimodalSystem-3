"""Security tests for UnifiedField discovery. Author: Zachary Dakota Hulse."""
import tempfile
import unittest
from pathlib import Path

from unifiedfield_discovery import (
    DiscoveryError, canonical_manifest_payload, evaluate_consensus,
    parse_llms_text, validate_manifest, verify_cache, verify_manifest_signature,
    write_offline_cache,
)


class DiscoveryTests(unittest.TestCase):
    def test_parse_is_untrusted_and_does_not_execute(self):
        parsed = parse_llms_text('# Catalog\n[Policy](docs/policy.md)\n<script>run()</script>')
        self.assertFalse(parsed['trusted'])
        self.assertEqual(parsed['links'], ['docs/policy.md'])
        self.assertIn('<script>', parsed['text'])

    def test_rejects_unsafe_links(self):
        for link in ('javascript:alert(1)', '//evil.test/x', 'https://user:pass@example.test'):
            with self.subTest(link=link), self.assertRaises(DiscoveryError):
                parse_llms_text(f'[bad]({link})')

    def test_rejects_duplicate_manifest_keys(self):
        from unifiedfield_discovery.llms_discovery import _strict_json
        with self.assertRaises(DiscoveryError):
            _strict_json(b'{"a":1,"a":2}', 100)

    def test_manifest_cannot_turn_discovery_into_authority(self):
        manifest = {
            'schema': 'heavenzfire.unifiedfield.discovery.v1',
            'author': 'Zachary Dakota Hulse', 'discovery_only': True,
            'execution_authority': True, 'capabilities': [], 'layer_verification': [],
        }
        with self.assertRaises(DiscoveryError):
            validate_manifest(manifest)

    def test_unapproved_capability_is_rejected(self):
        manifest = {
            'schema': 'heavenzfire.unifiedfield.discovery.v1',
            'author': 'Zachary Dakota Hulse', 'discovery_only': True,
            'execution_authority': False,
            'capabilities': [{'id': 'tool.x', 'authorization_status': 'abstain'}],
            'layer_verification': [],
        }
        with self.assertRaises(DiscoveryError):
            validate_manifest(manifest)

    def test_consensus_excludes_self_and_requires_two_independent_approvals(self):
        verdicts = [
            {'worker_id': 'self', 'verdict': 1, 'evidence_ref': 'self'},
            {'worker_id': 'w3', 'verdict': 1, 'evidence_ref': 'e3'},
            {'worker_id': 'w4', 'verdict': 1, 'evidence_ref': 'e4'},
        ]
        self.assertTrue(evaluate_consensus(verdicts, 'self')['ready'])
        verdicts.append({'worker_id': 'w5', 'verdict': -1, 'evidence_ref': 'e5'})
        self.assertFalse(evaluate_consensus(verdicts, 'self')['ready'])

    def test_consensus_does_not_count_duplicate_worker_or_boolean_verdict(self):
        repeated = [
            {'worker_id': 'w3', 'verdict': 1, 'evidence_ref': 'e3a'},
            {'worker_id': 'w3', 'verdict': 1, 'evidence_ref': 'e3b'},
            {'worker_id': 'w4', 'verdict': True, 'evidence_ref': 'e4'},
        ]
        result = evaluate_consensus(repeated, 'self')
        self.assertFalse(result['ready'])
        self.assertEqual(result['independent_approvals'], 1)

    def test_manifest_rejects_boolean_verdict(self):
        manifest = {
            'schema': 'heavenzfire.unifiedfield.discovery.v1',
            'author': 'Zachary Dakota Hulse', 'discovery_only': True,
            'execution_authority': False, 'capabilities': [],
            'layer_verification': [{'layer': 'x', 'verdict': True}],
        }
        with self.assertRaises(DiscoveryError):
            validate_manifest(manifest)

    def test_manifest_signature_is_detached_and_verifiable(self):
        try:
            from cryptography.hazmat.primitives import serialization
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        except ImportError:
            self.skipTest('cryptography is optional')
        key = Ed25519PrivateKey.generate()
        public = key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        manifest = {
            'schema': 'heavenzfire.unifiedfield.discovery.v1',
            'author': 'Zachary Dakota Hulse', 'discovery_only': True,
            'execution_authority': False, 'capabilities': [], 'layer_verification': [],
            'signature': {'algorithm': 'Ed25519', 'status': 'signed'},
        }
        signature = key.sign(canonical_manifest_payload(manifest))
        self.assertTrue(verify_manifest_signature(manifest, signature, public))
        changed = {**manifest, 'version': 'tampered'}
        self.assertFalse(verify_manifest_signature(changed, signature, public))

    def test_offline_cache_detects_tamper_and_staleness(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'llms.txt'
            cache = Path(tmp) / 'offline' / 'llms.txt'
            source.write_text('# local\n', encoding='utf-8')
            metadata = write_offline_cache(source, cache)
            self.assertEqual(verify_cache(cache)['reason'], 'ok')
            self.assertEqual(verify_cache(cache, max_age_seconds=1, now=metadata['cached_at_epoch'] + 5)['reason'], 'stale')
            cache.write_text('# altered\n', encoding='utf-8')
            self.assertEqual(verify_cache(cache)['reason'], 'tampered_or_corrupt')
            cache.with_name(cache.name + '.meta.json').write_text('{broken', encoding='utf-8')
            self.assertEqual(verify_cache(cache)['reason'], 'metadata_invalid')


if __name__ == '__main__':
    unittest.main()
