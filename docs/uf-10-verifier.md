# UF-10 Verifier

Repository: `HeavenzFire/EntangledMultimodalSystem-3`

The verifier is an independent, deterministic check over an ordered ledger snapshot using the `heavenzfire.event.v1` envelope.

## Decisions

- `+1 ALLOW`: structure, ordering, hash integrity, producer trust and all referenced evidence were independently verified.
- `0 ABSTAIN`: a required trust/evidence adapter is unavailable or returns an indeterminate result.
- `-1 DENY`: malformed data, replay/duplicate identity, sequence or clock regression, broken hash chain, untrusted producer, or digest mismatch.

Hard failures dominate abstentions. Missing adapters never imply approval.

## Hash definition

Event digest is SHA-256 over UTF-8 canonical JSON of the complete event with only `event_hash` omitted. Canonical JSON sorts object keys recursively and preserves array order. The next event's `previous_hash` must equal the prior event's declared `event_hash`. The first event in a supplied snapshot must omit `previous_hash`; verify a partial snapshot only when its trusted checkpoint boundary is separately established.

## Trust boundaries

The caller must supply `verifyProducer(producer, event)`, which returns `true`, `false`, or `null` (unknown). A real deployment must bind this adapter to authenticated process/principal identity and trusted keys; producer labels alone are not authentication.

When evidence references exist, the caller must supply `resolveEvidence(ref, event)` returning the exact bytes. The verifier checks SHA-256 and optional byte length. It does not fetch arbitrary URLs or trust a locator as evidence.

## Usage

```js
const { verifyLedger } = require('./src/assurance/verifier');

const result = verifyLedger(events, {
  verifyProducer: (producer, event) => trustedIdentityStore.verify(producer, event),
  resolveEvidence: (ref) => contentAddressedStore.read(ref.sha256)
});

if (result.decision !== 1) {
  // Block privileged actions and release; preserve findings for review.
}
```

## Test

Run with Node.js 18 or newer:

```sh
node --test tests/assurance/verifier.test.cjs
```

The test suite uses Node's built-in test runner and requires no third-party package.
