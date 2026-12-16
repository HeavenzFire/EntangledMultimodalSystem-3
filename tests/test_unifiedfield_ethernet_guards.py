# Copyright (c) 2026 Zachary Dakota Hulse.
"""Deterministic, offline tests for P01-P05 Ethernet resilience guards."""
import unittest

from src.unifiedfield_ethernet.guards import (
    AuthorizationContinuity, ContinuityGuard, DNSCache, DNSGuard,
    LinkGuard, MeshEvent, MeshGuard, RouteGuard, TernaryVerdict,
)


class EthernetGuardTests(unittest.TestCase):
    def test_p01_link_up_full_duplex(self):
        r = LinkGuard.evaluate(link_up=True, flap_count=0, speed_mbps=1000,
                               duplex="full", physical_path_ok=True)
        self.assertEqual(r.verdict, TernaryVerdict.APPROVE)

    def test_p01_flapping_rejected(self):
        r = LinkGuard.evaluate(link_up=True, flap_count=4, speed_mbps=1000,
                               duplex="full", physical_path_ok=True)
        self.assertEqual(r.verdict, TernaryVerdict.REJECT)

    def test_p01_missing_evidence_abstains(self):
        self.assertEqual(LinkGuard.evaluate(link_up=None, flap_count=0,
            speed_mbps=1000, duplex="full", physical_path_ok=True).verdict,
            TernaryVerdict.ABSTAIN)

    def test_p01_half_duplex_rejected(self):
        self.assertEqual(LinkGuard.evaluate(link_up=True, flap_count=0,
            speed_mbps=1000, duplex="half", physical_path_ok=True).verdict,
            TernaryVerdict.REJECT)

    def test_p02_route_healthy(self):
        self.assertEqual(RouteGuard.evaluate(route_present=True, reachable=True,
            route_path=["192.168.4.1", "10.0.0.1"]).verdict, TernaryVerdict.APPROVE)

    def test_p02_loop_rejected(self):
        self.assertEqual(RouteGuard.evaluate(route_present=True, reachable=True,
            route_path=["gw", "r1", "gw"]).verdict, TernaryVerdict.REJECT)

    def test_p02_blackhole_rejected(self):
        self.assertEqual(RouteGuard.evaluate(route_present=True, reachable=False,
            route_path=["gw"]).verdict, TernaryVerdict.REJECT)

    def test_p02_missing_route_evidence_abstains(self):
        self.assertEqual(RouteGuard.evaluate(route_present=None, reachable=True,
            route_path=[]).verdict, TernaryVerdict.ABSTAIN)

    def test_p03_offline_uses_cached_resolution(self):
        cache = DNSCache()
        cache.put("LOCAL.example", ["192.168.4.10"], ttl_seconds=30,
                  resolver_id="router", now=100)
        r = DNSGuard.evaluate(hostname="local.example", resolver_id=None,
            trusted_resolvers=set(), answers=None, cache=cache, offline=True, now=110)
        self.assertEqual(r.verdict, TernaryVerdict.APPROVE)

    def test_p03_expired_cache_abstains(self):
        cache = DNSCache()
        cache.put("local.example", ["192.168.4.10"], ttl_seconds=5,
                  resolver_id="router", now=100)
        r = DNSGuard.evaluate(hostname="local.example", resolver_id=None,
            trusted_resolvers=set(), answers=None, cache=cache, offline=True, now=106)
        self.assertEqual(r.verdict, TernaryVerdict.ABSTAIN)

    def test_p03_untrusted_resolver_rejected(self):
        r = DNSGuard.evaluate(hostname="example.org", resolver_id="evil",
            trusted_resolvers={"router"}, answers=["203.0.113.10"])
        self.assertEqual(r.verdict, TernaryVerdict.REJECT)

    def test_p03_rebinding_scope_change_rejected(self):
        r = DNSGuard.evaluate(hostname="service.example", resolver_id="router",
            trusted_resolvers={"router"}, answers=["127.0.0.1"],
            previous_addresses=["93.184.216.34"])
        self.assertEqual(r.verdict, TernaryVerdict.REJECT)

    def test_p04_queue_is_idempotent(self):
        auth = AuthorizationContinuity("local-user", 7, "caps-v1")
        q = ContinuityGuard()
        a = q.enqueue("task-1", b"payload", auth)
        b = q.enqueue("task-1", b"payload", auth)
        self.assertEqual(a, b)
        self.assertEqual(len(q.pending()), 1)

    def test_p04_conflicting_idempotency_key_rejected(self):
        auth = AuthorizationContinuity("local-user", 7, "caps-v1")
        q = ContinuityGuard()
        q.enqueue("task-1", b"payload", auth)
        with self.assertRaises(ValueError):
            q.enqueue("task-1", b"changed", auth)

    def test_p04_resume_preserves_auth_context(self):
        auth = AuthorizationContinuity("local-user", 7, "caps-v1")
        q = ContinuityGuard()
        q.checkpoint(auth)
        self.assertEqual(q.resume(auth).verdict, TernaryVerdict.APPROVE)

    def test_p04_auth_change_blocks_resume(self):
        auth = AuthorizationContinuity("local-user", 7, "caps-v1")
        q = ContinuityGuard()
        q.checkpoint(auth)
        changed = AuthorizationContinuity("local-user", 8, "caps-v2")
        self.assertEqual(q.resume(changed).verdict, TernaryVerdict.REJECT)

    def test_p05_authentication_uses_injected_verifier(self):
        mesh = MeshGuard({"peer-a"}, lambda peer, msg, sig: sig == b"valid")
        self.assertEqual(mesh.admit_peer("peer-a", b"hello", b"valid").verdict,
                         TernaryVerdict.APPROVE)
        self.assertEqual(mesh.admit_peer("peer-a", b"hello", b"bad").verdict,
                         TernaryVerdict.REJECT)

    def test_p05_unknown_peer_rejected(self):
        mesh = MeshGuard({"peer-a"}, lambda *_: True)
        self.assertEqual(mesh.admit_peer("peer-x", b"hello", b"sig").verdict,
                         TernaryVerdict.REJECT)

    def test_p05_partition_reconciliation_is_idempotent(self):
        mesh = MeshGuard({"peer-a"}, lambda *_: True)
        event = MeshEvent("e-1", "peer-a", 1, "sha256:abc")
        self.assertEqual(mesh.reconcile([event, event]).verdict, TernaryVerdict.APPROVE)
        self.assertEqual(mesh.reconcile([event]).evidence["total_events"], 1)

    def test_p05_conflicting_event_rejected(self):
        mesh = MeshGuard({"peer-a"}, lambda *_: True)
        mesh.reconcile([MeshEvent("e-1", "peer-a", 1, "sha256:abc")])
        r = mesh.reconcile([MeshEvent("e-1", "peer-a", 2, "sha256:changed")])
        self.assertEqual(r.verdict, TernaryVerdict.REJECT)


if __name__ == "__main__":
    unittest.main()
