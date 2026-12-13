# PeerLink Transport v1

Local-first WebRTC transport primitives for HeavenzFire. No hosted signaling, silent presence publication, or plaintext fallback is built in.

## Security model

- Identity pinning is mandatory. Exchange the 64-hex SHA-256 fingerprint out of band (QR, trusted local channel, or direct human comparison). A self-signed identity is not trusted merely because its signature verifies.
- A long-lived ECDSA P-256 identity signs an ephemeral ECDH P-256 key, protocol identifier, nonce, and issue time. Both sides verify the pinned identity before deriving keys.
- ECDH + HKDF-SHA-256 derives independent directional AES-256-GCM keys. A sorted handshake transcript yields the same session identifier at both peers.
- Authenticated session id, monotonic sequence, deterministic unique 96-bit nonce, and AES-GCM associated data reject tampering and replay/out-of-order frames.
- No plaintext fallback. Application frames are rejected until authenticated encryption is established.
- Presence is opt-in. Publication throws until grantConsent(); revocation sets local state offline. Remote presence has bounded leases and stale-sequence rejection.
- Signaling is an adapter boundary. Supply authenticated signal.send(peerId,message), and route incoming offers, answers, and ICE candidates to acceptOffer / acceptSignal. Signaling metadata is not end-to-end encrypted.

## NAT traversal

Pass iceServers to PeerLinkTransport. Configure STUN for address discovery and TURN as a relay fallback. Prefer short-lived TURN credentials and TLS/TCP on port 443 where appropriate. No third-party STUN/TURN provider is silently selected. Restrictive symmetric NAT/firewall cases require a reachable TURN relay; a direct path cannot be guaranteed.

## Integration

~~~js
const {createIdentity,PeerLinkTransport}=require('./src/peerlink');
const identity=await createIdentity();
const transport=new PeerLinkTransport({
  identity, signal:authenticatedSignalingAdapter, iceServers:runtimeIceServers,
  onMessage:({peerId,value})=>handlePeerMessage(peerId,value),
  onState:state=>auditPeerState(state)
});
// Pin the remote fingerprint using a trusted out-of-band exchange.
await transport.connect(remotePeerId,remoteFingerprint);
// On the receiver, pass the offer description to acceptOffer().
// Route answer and candidate messages to acceptSignal().
await transport.send(remotePeerId,{type:'ping',at:Date.now()});
~~~

## Presence

~~~js
transport.presence.grantConsent();
transport.presence.publish({state:'available',capabilities:['chat'],ttlMs:30000});
transport.presence.revokeConsent();
~~~

Do not publish device identifiers, precise location, installed-app lists, or capabilities without purpose-specific consent. Persist identity only in a user-controlled encrypted store; this module deliberately does not write private keys to localStorage.

## Production gates

- WebRTC requires a secure browser context (HTTPS or localhost) and supported browser APIs.
- The signaling adapter must authenticate senders, authorize peer IDs, rate-limit messages, and bind messages to intended connections. E2E identity pinning protects application payloads but does not hide signaling metadata or prevent signaling denial-of-service.
- This increment does not include a server, automatic relay provisioning, key persistence, discovery broadcast, or multi-device key management.
- Validate ICE policy, rate limits, identity revocation, key rotation, and browser interoperability before production deployment.
