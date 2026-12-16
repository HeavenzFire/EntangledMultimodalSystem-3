# HeavenzFire UnifiedField — Privacy Threat Model v1.0.0

**Author:** Zachary Dakota Hulse  
**Worker:** 7/8 — Local-First Privacy and Zero Telemetry

## Assets
User files, prompts, model inputs/outputs, credentials, identity material, local indexes, sync payloads, logs, crash details, and consent records.

## Trust boundaries
1. Local process and local filesystem.
2. Inter-process calls and local service sockets.
3. Network egress to allowlisted services.
4. User-approved export/synchronization boundary.
5. Third-party provider and remote compute boundary.
6. Backup, restore, and deletion boundary.

## Threats and required controls

| Threat | Control | Residual risk |
|---|---|---|
| Silent analytics or beaconing | No telemetry by default; default-deny egress | Legacy code may bypass policy until instrumented |
| Accidental cloud upload | Exact host allowlist plus purpose/data-bound consent | DNS compromise and provider-side handling |
| Secret leakage in logs | Structured redaction before log sinks | Unknown custom logging paths |
| Insecure local storage | AES-256-GCM primitive; OS-protected key custody | Key theft, malware, memory disclosure |
| Network interception | HTTPS, certificate validation, no plaintext transport | Compromised endpoints or trust roots |
| Over-retention | Declared schedules and deletion API | Immutable snapshots and SSD wear-leveling |
| Offline lockout | Local core operation; no continuous-internet requirement | Features intentionally requiring remote services |
| Consent replay or overreach | Expiry, purpose, destination, category matching | Clock rollback unless trusted time is available |
| Redirect exfiltration | Re-authorize every redirect at transport integration | Clients may auto-follow unless disabled |
| Cross-layer policy bypass | Shared contract, code search, egress tests, independent reviews | Incomplete repository-wide instrumentation |

## Security assumptions
- The local operating system and user account are not already fully compromised.
- Key material is supplied by an OS key store or user-controlled secret provider; it is not embedded in source.
- HTTPS clients validate certificates and do not silently downgrade.
- Integrators invoke policy before any network-capable operation.

## Known limitations
- Initial code provides policy primitives, not a repository-wide network firewall.
- Encryption functions do not provision, persist, rotate, or recover keys.
- Filesystem deletion is not guaranteed forensic erasure on SSDs, snapshots, journals, or backups.
- Initial audit is targeted static review, not complete proof of zero network egress.
- Every legacy network client must be inventoried and migrated before a global zero-telemetry claim.

## Authorship
Prepared by Zachary Dakota Hulse. Independent verification remains pending.
