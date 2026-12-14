"""Adversarial and contract tests for the UF-18 Oasis bridge."""
import unittest

from integrations.oasis_bridge import (
    AuthorizationError,
    BridgeMode,
    DataClass,
    DeliveryError,
    EventValidationError,
    OasisBridge,
    OasisEvent,
)


class MemoryTransport:
    def __init__(self, fail=False):
        self.events = []
        self.fail = fail

    def send(self, event):
        if self.fail:
            raise RuntimeError("simulated transport outage")
        self.events.append(event.event_id)


def allow_all(event, destination):
    return True


class OasisBridgeTests(unittest.TestCase):
    def event(self, event_id="evt-1", classification=DataClass.INTERNAL, payload=None):
        return OasisEvent(
            event_id=event_id,
            event_type="family.support.requested",
            source="test",
            classification=classification,
            payload=payload if payload is not None else {"status": "opened"},
        )

    def test_hybrid_records_locally_and_delivers_only_with_opt_in(self):
        local, remote = MemoryTransport(), MemoryTransport()
        bridge = OasisBridge(
            mode=BridgeMode.HYBRID,
            local_transport=local,
            remote_transport=remote,
            allow_remote=True,
        )
        bridge.publish(self.event(classification=DataClass.PUBLIC), allow_all)
        self.assertEqual(local.events, ["evt-1"])
        self.assertEqual(remote.events, ["evt-1"])
        self.assertTrue(bridge.ledger.verify())

    def test_hybrid_without_remote_opt_in_is_local_only(self):
        local, remote = MemoryTransport(), MemoryTransport()
        bridge = OasisBridge(
            local_transport=local, remote_transport=remote, allow_remote=False
        )
        bridge.publish(self.event(classification=DataClass.PUBLIC), allow_all)
        self.assertEqual(local.events, ["evt-1"])
        self.assertEqual(remote.events, [])

    def test_offline_never_contacts_remote(self):
        remote = MemoryTransport()
        bridge = OasisBridge(
            mode=BridgeMode.OFFLINE,
            remote_transport=remote,
            allow_remote=True,
        )
        bridge.publish(self.event(), allow_all)
        self.assertEqual(remote.events, [])
        self.assertEqual(len(bridge.ledger.snapshot()), 1)

    def test_restricted_data_never_leaves_local_boundary(self):
        local, remote = MemoryTransport(), MemoryTransport()
        bridge = OasisBridge(
            local_transport=local, remote_transport=remote, allow_remote=True
        )
        bridge.publish(self.event(classification=DataClass.RESTRICTED), allow_all)
        self.assertEqual(local.events, ["evt-1"])
        self.assertEqual(remote.events, [])


    def test_internal_data_never_leaves_local_boundary(self):
        local, remote = MemoryTransport(), MemoryTransport()
        bridge = OasisBridge(
            local_transport=local, remote_transport=remote, allow_remote=True
        )
        bridge.publish(self.event(classification=DataClass.INTERNAL), allow_all)
        self.assertEqual(local.events, ["evt-1"])
        self.assertEqual(remote.events, [])

    def test_local_denial_fails_closed_without_recording(self):
        bridge = OasisBridge()
        with self.assertRaises(AuthorizationError):
            bridge.publish(self.event(), lambda event, destination: False)
        self.assertEqual(bridge.seen_count, 0)
        self.assertEqual(bridge.ledger.snapshot(), [])

    def test_remote_denial_keeps_hybrid_event_local(self):
        local, remote = MemoryTransport(), MemoryTransport()
        bridge = OasisBridge(
            local_transport=local, remote_transport=remote, allow_remote=True
        )
        bridge.publish(
            self.event(classification=DataClass.PUBLIC),
            lambda event, destination: destination == "local",
        )
        self.assertEqual(local.events, ["evt-1"])
        self.assertEqual(remote.events, [])

    def test_remote_outage_queues_event_for_retry(self):
        local, remote = MemoryTransport(), MemoryTransport(fail=True)
        bridge = OasisBridge(
            local_transport=local, remote_transport=remote, allow_remote=True
        )
        with self.assertRaises(DeliveryError):
            bridge.publish(self.event(classification=DataClass.PUBLIC), allow_all)
        self.assertEqual(bridge.pending_count, 1)
        remote.fail = False
        self.assertEqual(bridge.flush(allow_all), 1)
        self.assertEqual(bridge.pending_count, 0)
        self.assertEqual(remote.events, ["evt-1"])

    def test_retry_requires_fresh_remote_authorization(self):
        remote = MemoryTransport(fail=True)
        bridge = OasisBridge(remote_transport=remote, allow_remote=True)
        with self.assertRaises(DeliveryError):
            bridge.publish(self.event(classification=DataClass.PUBLIC), allow_all)
        remote.fail = False
        self.assertEqual(
            bridge.flush(lambda event, destination: False), 0
        )
        self.assertEqual(bridge.pending_count, 1)

    def test_duplicate_event_id_is_rejected(self):
        bridge = OasisBridge()
        bridge.publish(self.event(), allow_all)
        with self.assertRaises(EventValidationError):
            bridge.publish(self.event(), allow_all)

    def test_invalid_schema_is_rejected(self):
        bridge = OasisBridge()
        event = OasisEvent(
            event_id="evt-1",
            event_type="test",
            source="test",
            payload={},
            schema="heavenzfire.event.v0",
        )
        with self.assertRaises(EventValidationError):
            bridge.publish(event, allow_all)

    def test_non_json_payload_is_rejected(self):
        bridge = OasisBridge()
        with self.assertRaises(EventValidationError):
            bridge.publish(self.event(payload={"bad": object()}), allow_all)

    def test_oversized_event_is_rejected(self):
        bridge = OasisBridge()
        event = self.event(payload={"blob": "x" * 70000})
        with self.assertRaises(EventValidationError):
            bridge.publish(event, allow_all)

    def test_missing_authorizer_is_rejected(self):
        bridge = OasisBridge()
        with self.assertRaises(AuthorizationError):
            bridge.publish(self.event(), None)

    def test_ledger_detects_record_tampering(self):
        bridge = OasisBridge()
        bridge.publish(self.event("evt-1"), allow_all)
        bridge.publish(self.event("evt-2"), allow_all)
        self.assertTrue(bridge.ledger.verify())
        bridge.ledger._records[0]["hash"] = "f" * 64
        self.assertFalse(bridge.ledger.verify())


    def test_local_transport_failure_does_not_commit_or_mark_seen(self):
        local = MemoryTransport(fail=True)
        bridge = OasisBridge(local_transport=local)
        with self.assertRaises(RuntimeError):
            bridge.publish(self.event(), allow_all)
        self.assertEqual(bridge.seen_count, 0)
        self.assertEqual(bridge.ledger.snapshot(), [])
        local.fail = False
        bridge.publish(self.event(), allow_all)
        self.assertEqual(bridge.seen_count, 1)
        self.assertTrue(bridge.ledger.verify())

    def test_online_mode_requires_remote_authorization(self):
        remote = MemoryTransport()
        bridge = OasisBridge(
            mode=BridgeMode.ONLINE,
            remote_transport=remote,
            allow_remote=True,
        )
        with self.assertRaises(AuthorizationError):
            bridge.publish(
                self.event(classification=DataClass.PUBLIC),
                lambda event, destination: destination == "local",
            )
        self.assertEqual(remote.events, [])
        # A denied attempt must not consume the event ID.
        bridge.publish(self.event(classification=DataClass.PUBLIC), allow_all)
        self.assertEqual(remote.events, ["evt-1"])


if __name__ == "__main__":
    unittest.main()
