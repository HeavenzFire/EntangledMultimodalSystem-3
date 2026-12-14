# UF-27 Private Line

A fail-closed, local-first private-message envelope and policy layer for the
HeavenzFire Unified Field. This is a core library, not a deployed chat service.

## Security model

- Offline route is the default and needs no network endpoint.
- Local route accepts loopback HTTP only.
- Online route requires HTTPS and explicit per-route user approval.
- Sender and recipient identifiers must be explicitly trusted.
- Message bodies are encrypted through an injected authenticated-encryption
  provider; there is no plaintext fallback.
- Associated data authenticates schema, message ID, channel, sender, recipient,
  and timestamp.
- Recipient checks, ciphertext digest checks, and in-process replay rejection
  happen before content is returned.
- Ledger events use `heavenzfire.event.v1` and contain metadata/digest only;
  never message text, ciphertext, or endpoint details.

## Cryptographic integration — mandatory before production

Implement `AeadProvider` with a maintained, audited AEAD library (for example
libsodium XChaCha20-Poly1305). Use unique nonces, authenticated decryption,
key separation per identity/channel, secure key storage, rotation/revocation,
and authenticated peer-key enrollment. The adapter's ciphertext format and
nonce handling must be specified and tested. Do not use the reversible test
double in production. The current module deliberately does not claim to
provide production cryptography or end-to-end identity authentication.

## Usage

```python
from private_line import PrivateLine, Route

line = PrivateLine(identity="alice", trusted_peers={"bob"},
                   crypto=your_audited_aead_provider)
envelope = line.seal(channel_id="family", recipient_id="bob",
                     plaintext="hello", route=Route("offline"))
```

Network delivery, durable replay storage, identity enrollment, key lifecycle,
multi-device sync, attachments, and user interface integration are separate
deployment work and are not implemented here.

## Tests

```bash
python -m unittest discover -s tests -p "test_private_line.py" -v
```

Tests use a clearly marked reversible fake provider to exercise policy,
integrity, replay, and ledger behavior. They do not validate real cryptography.
