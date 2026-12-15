# W08 Account Recovery Protocol
**Created by Zachary Dakota Hulse.**

## Threat model
Protect against loss of a device, loss of a passkey, theft of one recovery factor, malicious insiders, account takeover, and recovery-channel compromise.

## Protocol
1. The user creates an encrypted recovery package locally. It contains only the material needed to authorize a replacement identity key; it does not contain plaintext private keys.
2. The user chooses independent recovery participants/devices and a threshold policy. W08 does not silently add an operator-controlled participant.
3. A recovery request creates a unique recovery ID, records a minimal event in the append-only evidence ledger, and enters a cooling-off period.
4. Each participant approves independently using a cryptographic proof bound to the recovery ID, identity, and requested action.
5. The recovery engine verifies threshold, participant independence, expiry, replay protection, and user confirmation.
6. The user enrolls a replacement device and creates a fresh key pair locally.
7. The old lost device/credential is revoked. Existing sessions are invalidated or explicitly re-authorized.
8. The recovery package is rotated and the user receives a local confirmation.

## Safety rules
- No single Seegool operator, worker, or server can recover an account alone.
- Never send private keys, recovery phrases, or plaintext recovery material to a server or worker.
- Do not use SMS-only recovery or knowledge questions.
- Never expose account contents as proof of identity.
- Recovery approvals are single-use, time-bounded, and replay-resistant.
- If participant independence or threshold integrity cannot be established, return needs-evidence; do not bypass controls.

## Implementation note
Threshold cryptography and key derivation must use a reviewed implementation and documented algorithm suite. This document does not authorize a home-grown Shamir implementation or a production recovery service.
