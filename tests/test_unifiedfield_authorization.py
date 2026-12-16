# Copyright (c) 2026 Zachary Dakota Hulse.
"""Security regression tests for HeavenzFire UnifiedField authorization."""
import unittest

from src.heavenzfire_unifiedfield.authorization import (
    AuthorizationRequest, DeniedError, LocalGrantAuthority, PolicyDecisionPoint,
    PolicyEnforcementPoint, Principal,
)


class AuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.now = [1_800_000_000]
        self.authority = LocalGrantAuthority(b"k" * 32, clock=lambda: self.now[0])
        self.principal = Principal("alice", "device-01", "tool-search")
        self.token = self.authority.issue(self.principal, "search:read",
                                          "index:public", 60)

    def request(self, nonce="n" * 24, **overrides):
        principal = overrides.get("principal", self.principal)
        return AuthorizationRequest(
            principal, overrides.get("capability", "search:read"),
            overrides.get("resource", "index:public"), nonce
        )

    def test_valid_grant_approves_once(self):
        decision = self.authority.authorize(self.request(), self.token)
        self.assertEqual(decision.verdict, 1)
        self.assertTrue(decision.approved)

    def test_replay_is_rejected(self):
        request = self.request()
        self.assertEqual(self.authority.authorize(request, self.token).verdict, 1)
        self.assertEqual(self.authority.authorize(request, self.token).verdict, -1)

    def test_expired_grant_is_rejected(self):
        self.now[0] += 60
        self.assertEqual(self.authority.authorize(self.request(), self.token).verdict, -1)

    def test_revoked_grant_is_rejected(self):
        claims = self.authority._verify(self.token)
        self.authority.revoke(claims.grant_id)
        self.assertEqual(self.authority.authorize(self.request(), self.token).verdict, -1)

    def test_identity_binding_is_enforced(self):
        other = Principal("alice", "device-02", "tool-search")
        self.assertEqual(self.authority.authorize(
            self.request(principal=other), self.token).verdict, -1)

    def test_capability_and_resource_are_scoped(self):
        self.assertEqual(self.authority.authorize(
            self.request(capability="search:write"), self.token).verdict, -1)
        self.assertEqual(self.authority.authorize(
            self.request(resource="index:private"), self.token).verdict, -1)

    def test_missing_nonce_abstains_and_pep_fails_closed(self):
        pdp = PolicyDecisionPoint(self.authority)
        pep = PolicyEnforcementPoint(pdp)
        request = self.request(nonce="")
        self.assertEqual(pdp.decide(request, self.token).verdict, 0)
        with self.assertRaises(DeniedError):
            pep.enforce(request, self.token)

    def test_missing_grant_denies(self):
        pdp = PolicyDecisionPoint(self.authority)
        self.assertEqual(pdp.decide(self.request(), None).verdict, -1)

    def test_tampered_token_is_rejected(self):
        tampered = self.token[:-1] + ("A" if self.token[-1] != "A" else "B")
        self.assertEqual(self.authority.authorize(self.request(), tampered).verdict, -1)

    def test_invalid_ttl_is_rejected(self):
        with self.assertRaises(ValueError):
            self.authority.issue(self.principal, "x", "y", 0)


if __name__ == "__main__":
    unittest.main()
