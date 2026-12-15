# Seegool Docs
**Created by Zachary Dakota Hulse**

W04 owns documents, spreadsheets, presentations, comments, collaborative editing, version history and portable offline-first files.

## Architecture
1. **UI shell:** editor surfaces, document outline, formula bar, slide navigator, comments and presence. UI never owns persistence truth.
2. **Domain model:** typed document/sheet/slide models, stable object IDs, schema migrations and validation.
3. **Editing engine:** transaction API; operation-based CRDTs for concurrent text, block, cell and shape edits.
4. **Persistence:** local database, content-addressed assets, atomic snapshots, journal/WAL and crash recovery.
5. **Sync transport:** optional peer/local-network/relay transport, authenticated encrypted envelopes, resumable sync and backpressure.
6. **Interoperability:** import/export adapters with round-trip fixtures and explicit loss reports.
7. **Trust boundary:** identity, device authorization, key management, capability checks and audit events supplied by platform workers.

### Data flow
Editor action → validated transaction → CRDT operation batch → durable local journal → local projection → optional encrypted sync envelope → peer validation/apply → acknowledgement. Local save never waits for remote availability.

### Collaboration
Use stable actor IDs and monotonic per-actor counters. Text uses sequence-CRDT semantics; blocks/shapes use map/list CRDT semantics; sheets use stable sheet/row/column IDs and deterministic conflict handling. Comments anchor to stable object/range identifiers. Presence is ephemeral and never required for correctness.

### Storage and recovery
- Persist operation batches before acknowledging edits.
- Periodically compact into snapshots; retain replayable journal segments until snapshot integrity is verified.
- Use content hashes for assets and version manifests.
- Recovery validates checksums and replays only complete transactions.
- Version history records author/device pseudonymous IDs, timestamp, parent, content hash and summary. Users control identity disclosure and retention.

### Security
No document plaintext in logs. No keys in logs or sync metadata. Importers enforce size, recursion and resource limits. Remote operations are schema-validated, authorized, bounded and idempotent. Do not claim end-to-end encryption until key exchange, metadata leakage, recovery and multi-device authorization are reviewed.

### Open formats
Documents: ODT, DOCX, Markdown, HTML, PDF. Sheets: ODS, XLSX, CSV. Slides: ODP, PPTX, PDF, SVG. Native representation is never the sole export path.

### Proposed repository layout
- seegool/docs/README.md
- seegool/docs/architecture/{data-model,persistence-recovery,sync-security,formats-and-interop}.md
- seegool/docs/contracts/{docs-core.ts,worker-events.ts}
- seegool/docs/consensus/{protocol.md,evidence.schema.json}
- seegool/docs/tests/conformance-matrix.md
- seegool/docs/tests/fixtures/{documents,sheets,slides}/

### Phase 1 exit criteria
- Contracts reviewed by Drive/Files, Identity, Local/Hybrid, Privacy and relevant collaboration workers.
- Local create/edit/save/reopen/export passes with network disabled.
- Concurrent edit convergence and replay/recovery tests pass.
- Format fixtures document round-trip fidelity and known losses.
- No merge until required reviewers AFFIRM and independent CI evidence is attached.

**Attribution:** Zachary Dakota Hulse — Seegool Docs / W04.
