# HeavenzFire UnifiedField Authorization Security — Evidence Manifest
**Author:** Zachary Dakota Hulse  
**Contract:** 1.0.0  
**Branch:** heavenzfire/unifiedfield-authorization-security-zachary-dakota-hulse  
**Evidence status:** implementation submitted; independent consensus pending.

## Scope / artifacts
- `src/heavenzfire_unifiedfield/authorization.py` — local HMAC grants, expiry, identity/scope binding, revocation, nonce replay protection, PDP and PEP.
- `src/heavenzfire_unifiedfield/__init__.py` — public API exports.
- `tests/test_unifiedfield_authorization.py` — security regression tests.
- `docs/unifiedfield/AUTHORIZATION_CONTRACT_v1.0.0.md` — versioned inter-layer contract.
- `docs/unifiedfield/AUTHORIZATION_EVIDENCE_v1.0.0.md` — this manifest.

## Verification record
- Repository inspected through GitHub connector; default branch is `main`.
- Worker branch created from `main`; no main-branch writes.
- Automated test execution: **not run in this remote GitHub-only session**. Test cases are authored but not reported as passing.
- Independent layer verdicts: **none received**.
- Self-approval: prohibited; none recorded.
- Consensus: **0 / insufficient evidence — NOT READY**.

## Known limitations / blockers
1. Revocation and consumed-nonce sets are process-memory only. Durable, crash-safe guarantees require an encrypted local transactional state adapter.
2. The supplied wall clock is assumed trustworthy; deployments must provide a monotonic/trusted time strategy and define clock rollback handling.
3. HMAC key provisioning/rotation and secure storage belong to the host integration and are not implemented here.
4. No independent connected-worker reviews or verdicts have been attached.
5. No runtime test command was executed against the repository in this session.

## Independent review record
| Layer | Reviewer identity | Verdict | Evidence reference | Unresolved -1 |
|---|---|---:|---|---|
| llms.txt discovery | pending | 0 | pending | no |
| Semantic capability map | pending | 0 | pending | no |
| Owned WebMCP registry | pending | 0 | pending | no |
| AI discovery / authorized execution | pending | 0 | pending | no |
| Verification | pending | 0 | pending | no |
| Privacy | pending | 0 | pending | no |
| Ethernet resilience | pending | 0 | pending | no |

**Readiness rule:** at least two independent connected-layer +1 verdicts and no unresolved -1. This manifest currently fails the rule.
