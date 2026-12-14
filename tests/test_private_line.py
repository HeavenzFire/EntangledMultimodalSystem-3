import base64
import hashlib
import unittest

from private_line import (
    EVENT_SCHEMA, PrivateLine, PrivateLineError, PrivateMessage, Route,
    validate_route,
)


class TestOnlyCrypto:
    """Reversible test double; NOT cryptography and never for production."""
    def encrypt(self, plaintext, associated_data):
        return bytes(b ^ 0xA5 for b in plaintext) + hashlib.sha256(associated_data).digest()[:8]

    def decrypt(self, ciphertext, associated_data):
        if ciphertext[-8:] != hashlib.sha256(associated_data).digest()[:8]:
            raise ValueError("authentication failed")
        return bytes(b ^ 0xA5 for b in ciphertext[:-8])


class PrivateLineTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.crypto = TestOnlyCrypto()
        self.alice = PrivateLine(identity="alice", trusted_peers={"bob"},
                                 crypto=self.crypto, event_sink=self.events.append,
                                 clock=lambda: 1700000000)
        self.bob = PrivateLine(identity="bob", trusted_peers={"alice"},
                               crypto=self.crypto, event_sink=self.events.append,
                               clock=lambda: 1700000000)

    def test_seal_open_round_trip_and_metadata_only_ledger(self):
        msg = self.alice.seal(channel_id="family", recipient_id="bob",
                              plaintext="private payload",
                              route=Route("offline"))
        self.assertEqual(self.bob.open(msg), "private payload")
        self.assertEqual([e["event_type"] for e in self.events],
                         ["private_line.sealed", "private_line.opened"])
        serialized = repr(self.events)
        self.assertNotIn("private payload", serialized)
        self.assertNotIn(msg.ciphertext_b64, serialized)
        self.assertEqual(msg.schema, EVENT_SCHEMA)

    def test_plaintext_is_never_returned_as_ciphertext(self):
        msg = self.alice.seal(channel_id="family", recipient_id="bob",
                              plaintext="secret", route=Route("offline"))
        self.assertNotIn("secret", msg.ciphertext_b64)

    def test_untrusted_recipient_rejected(self):
        with self.assertRaisesRegex(PrivateLineError, "recipient_not_trusted"):
            self.alice.seal(channel_id="family", recipient_id="mallory",
                            plaintext="secret", route=Route("offline"))

    def test_remote_requires_consent_and_https(self):
        with self.assertRaisesRegex(PrivateLineError, "explicit_consent"):
            validate_route(Route("online", "https://relay.example"))
        with self.assertRaisesRegex(PrivateLineError, "requires_https"):
            validate_route(Route("online", "http://relay.example", True))
        validate_route(Route("online", "https://relay.example", True))

    def test_local_route_must_be_loopback(self):
        validate_route(Route("local", "http://127.0.0.1:18990"))
        with self.assertRaisesRegex(PrivateLineError, "loopback"):
            validate_route(Route("local", "http://192.0.2.5:18990"))

    def test_wrong_recipient_rejected(self):
        msg = self.alice.seal(channel_id="family", recipient_id="bob",
                              plaintext="secret", route=Route("offline"))
        with self.assertRaisesRegex(PrivateLineError, "wrong_recipient"):
            self.alice.open(msg)

    def test_replay_rejected(self):
        msg = self.alice.seal(channel_id="family", recipient_id="bob",
                              plaintext="secret", route=Route("offline"))
        self.bob.open(msg)
        with self.assertRaisesRegex(PrivateLineError, "replayed_message"):
            self.bob.open(msg)

    def test_ciphertext_tampering_rejected(self):
        msg = self.alice.seal(channel_id="family", recipient_id="bob",
                              plaintext="secret", route=Route("offline"))
        altered = PrivateMessage(**{**msg.__dict__, "ciphertext_b64":
                                   base64.b64encode(b"tampered").decode()})
        with self.assertRaisesRegex(PrivateLineError, "integrity_mismatch"):
            self.bob.open(altered)

    def test_message_size_limit(self):
        with self.assertRaisesRegex(PrivateLineError, "message_too_large"):
            self.alice.seal(channel_id="family", recipient_id="bob",
                            plaintext="x" * (64 * 1024 + 1), route=Route("offline"))

    def test_crypto_failure_fails_closed(self):
        class Broken:
            def encrypt(self, *_):
                raise RuntimeError("provider unavailable")
            def decrypt(self, *_):
                raise RuntimeError("provider unavailable")
        sender = PrivateLine(identity="alice", trusted_peers={"bob"}, crypto=Broken())
        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            sender.seal(channel_id="family", recipient_id="bob",
                        plaintext="secret", route=Route("offline"))


if __name__ == "__main__":
    unittest.main()
