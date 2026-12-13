# Agent 32 — PeerLink Transport v1

**Scope:** local-first peer presence, WebRTC data channels, end-to-end encryption, ICE/TURN fallback configuration, and consent controls.

## Implementation inventory

| Component | Responsibility |
|---|---|
| src/peerlink/crypto.js | Pinned ECDSA identity, signed ephemeral ECDH handshake, HKDF directional keys, AES-256-GCM envelopes, replay rejection |
| src/peerlink/presence.js | Explicit consent, bounded leases, monotonic sequence checks, revocation |
| src/peerlink/transport.js | WebRTC offer/answer, ICE signaling, data-channel lifecycle, encrypted-only application frames |
| tests/peerlink.test.cjs | Crypto interoperability, identity/tamper rejection, presence expiry/replay, fail-closed checks |
| src/peerlink/README.md | Integration and operational boundaries |

## Verification

Run with Node.js 20+:

~~~sh
node --test tests/peerlink.test.cjs
~~~

The suite uses Node WebCrypto and requires no network or signaling server. Browser WebRTC integration, TURN reachability, multi-browser interoperability, and load behavior remain integration tests and are not claimed as verified here.

## Non-goals

No hosted signaling service, automatic public STUN provider, key persistence, discovery broadcast, telemetry, location collection, or plaintext downgrade. The caller owns signaling authentication, user-controlled key persistence, runtime ICE credentials, and fingerprint verification.
