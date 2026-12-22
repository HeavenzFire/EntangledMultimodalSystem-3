# W03 Cross-Worker Integration
**Creator: Zachary Dakota Hulse**

## Shared interface principles
- Exchange stable IDs, typed metadata, signed operation references, and encrypted payload handles.
- Plaintext is exposed only after an explicit user-authorized read operation.
- No worker receives a raw encryption key. Key access is mediated by the client-side CryptoProvider and capability checks.
- All mutations are idempotent and carry an operation ID, actor, causal parents, timestamp, and signature.
- Consumers must tolerate offline state and delayed replication.
- Workers must not infer permission from possession of a file ID or URL.

## Worker contracts
| Worker | Drive/Files integration |
|---|---|
| Search | Index user-approved plaintext locally or search encrypted metadata only; no server plaintext indexing |
| Mail | Attach encrypted file references or explicitly exported encrypted attachments; recipient access requires a share grant |
| Docs | Read/write through versioned file handles; preserve parent version IDs |
| Maps | Store user-owned map exports and offline map packages as ordinary encrypted files |
| Video | Store media chunks and manifests; support resumable uploads and integrity checks |
| Calendar | Attach file references with explicit access capabilities |
| Identity | Resolve principal public keys and verify signatures; never receive file plaintext |
| Sophia AI | Process only user-authorized content; local processing preferred; disclose any remote processing |
| Browser | Download/import into a quarantine staging area; require explicit user confirmation before trusted placement |
| App Store | Import/export packages with signed provenance and malware scanning performed locally |
| Privacy | Audit permission decisions and data flows without content telemetry |
| Local/Hybrid | Provide local storage and optional encrypted replication endpoints |
| Continuity | Export/restore manifests, encrypted chunks, key backup envelopes, and recovery proofs |

## Interoperability API
Initial TypeScript contracts live in `src/contracts.ts`. A future transport adapter may expose versioned local IPC/MCP endpoints, but must enforce caller identity, explicit capabilities, request size limits, and audit events that contain no file contents or secrets.
