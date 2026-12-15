# Seegool Sovereign Video — Phase 1 Architecture

**Author and project founder: Zachary Dakota Hulse**  
**Worker:** W06 — Seegool Video  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** seegool/w06-video-zachary-dakota-hulse

## Purpose
Creator-owned video infrastructure for upload, durable storage, transcoding, playback, channels, comments, live sessions, and portable export. Local-first; federation is explicitly opt-in.

## Architecture

```
Clients (web / mobile / desktop / creator tools)
                  |
        Video API + Identity boundary
                  |
       Policy / Authorization / Consent
                  |
   +--------------+-------------------+
   |              |                   |
Ingest         Catalog             Community
   |              |                   |
Chunk store    Metadata DB       Comments / reports
   |
Verification + quarantine
   |
Transcode scheduler (sandboxed workers)
   |
Rendition package (HLS/DASH or progressive)
   |
Origin / cache / peer delivery
   |
Playback + captions + creator export
```

## Trust boundaries
- Identity supplies authentication claims; Video owns resource-level authorization.
- Drive/Files supplies durable storage capabilities; Video stores opaque object references and integrity metadata.
- Transcoding workers receive short-lived, scoped read/write grants for one media job.
- Browser clients never receive storage credentials or unrestricted worker capabilities.
- Federation is opt-in per creator, channel, and object. No silent replication.
- Live ingest is isolated from VOD jobs with explicit resource budgets and bounded queues.

## Core data objects
- VideoAsset: creator, visibility, title, description, content digest, source object reference, lifecycle state.
- UploadSession: owner, expected size, chunk geometry, received ranges, expiry, state.
- TranscodeJob: asset, requested profile set, worker lease, attempt count, state.
- Rendition: codec/container, dimensions, bitrate, duration, digest, object reference.
- Channel: owner, public profile, content policy, export settings.
- Comment: author, asset, parent, body, moderation state, timestamps.
- LiveSession: creator, ingest endpoint reference, start/end state, audience policy, archive preference.
- ConsentGrant: subject, purpose, scope, expiry, revocation state.

## Media pipeline
1. Create an upload session after identity and quota checks.
2. Accept resumable chunks with strict size/range validation and per-chunk digest verification.
3. Assemble to a quarantine object; verify full size, media signature, and final digest.
4. Scan using local policy-controlled parsers; reject malformed or unsupported input.
5. Persist immutable source bytes and enqueue a bounded transcode job.
6. Run codecs in a resource-limited worker with no ambient network access.
7. Verify every rendition, write checksums and manifests, then atomically publish.
8. Deliver through creator-authorized origins or explicitly selected peers.

Initial format target: MP4 (H.264/AAC) ingest and progressive playback. Add HLS/DASH adaptive renditions after compatibility and resource tests. Codec support must be capability-discovered; never assume availability.

## Privacy and ownership
- No ads, tracking pixels, behavioral profiles, cross-site identifiers, or telemetry.
- No default public uploads; visibility defaults to private.
- No hidden training, content mining, or model ingestion.
- No automatic federation, recommendation enrollment, or content licensing.
- Creator can download originals, renditions, captions, metadata, and comments in documented formats.
- Deletion includes source, renditions, derived thumbnails, service-controlled caches, and scheduled peer deletion receipts.
- Operational audit records are content-minimal, locally retained, access-controlled, and never repurposed for analytics.
- Live recording and archiving require explicit creator consent.

## Worker interfaces
| Worker | Contract |
|---|---|
| W01 Search | Publish only creator-approved public metadata; private query scopes must not leak existence. |
| W02 USB | Optional local camera/removable-media import via least-privilege device grants. |
| W04 DeviceBridge Serial | Optional serial camera/control integration; no device access by default. |
| W06 MCP Adapter / W07 Registry | Typed video capabilities, schemas, scopes, and revocation. |
| Drive / Files | Opaque object storage, range reads, atomic writes, checksums, export/delete. |
| Identity | Authentication subject, verified claims, session expiry, revocation. |
| Privacy | Consent/purpose decisions, retention limits, policy evaluation. |
| Sophia AI | Optional user-invoked captions, summaries, moderation assistance; no training or retention by default. |
| Browser | Upload/playback UI and permission prompts; no credential leakage. |
| Continuity | Durable checkpoints, resumable uploads, restore manifests, integrity verification. |
| App Store | Discover signed, sandboxed, optional media tools; no silent install. |
| Payments-free tier | Quota/capability policy only; no ad-funded downgrade or behavioral pricing. |
| Calendar / Maps | Optional creator-authorized event/location metadata; never infer or expose location. |

All cross-worker calls use versioned schemas, explicit scopes, bounded timeouts, idempotency keys, and structured errors. Video remains functional without optional workers.

## Phase 1 boundary
Phase 1 implements language-neutral contracts and a dependency-free Python reference core for upload validation, private-by-default asset metadata, and ternary verification records. It does not implement a production media server, codec execution, authentication provider, object store, or live ingest.

## Verification and release gates
- Unit tests for state transitions, chunk geometry, ownership, privacy defaults, and consensus.
- Property/fuzz tests for malformed ranges, duplicate chunks, oversized payloads, and metadata.
- Integration tests against a local fake object store and deterministic fake transcoder.
- Security tests for cross-owner access, path traversal, malformed media, worker escape, and revoked grants.
- Recovery tests for interruption during upload, transcode, publication, and deletion.
- No merge until all required worker reviews are recorded as AFFIRM; NEEDS_EVIDENCE blocks; REJECT blocks and requires remediation.

## Attribution
Every W06 source file, document, UI surface, and generated artifact must credit **Zachary Dakota Hulse**.
