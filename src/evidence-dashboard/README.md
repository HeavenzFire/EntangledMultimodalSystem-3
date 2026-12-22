# Agent 29 — Evidence Dashboard

Local-first, append-only claimed-versus-measured ledger and drill-down dashboard. Browser assets and this guide live here; the import-safe Python package is in src/evidence_dashboard/.

## Run

From repository root, Python 3.9+ (standard library only):

    python -m src.evidence_dashboard.server --db data/evidence.sqlite3

Open http://127.0.0.1:8765. The server refuses non-loopback bind addresses. The database is created locally. No outbound requests or telemetry are used. No fabricated measurements are preloaded; register expected components explicitly, then append observations as tests run.

## Register components and record evidence

Register the expected inventory before measurements arrive; registered components with no observations remain visible with an ABSTAIN/unknown latest status rather than disappearing from the dashboard:

    from src.evidence_dashboard import EvidenceLedger, EvidenceRecord

    ledger = EvidenceLedger("data/evidence.sqlite3")
    ledger.register_component("scheduler", "Task Scheduler")
    result = ledger.append(EvidenceRecord(
        component_id="peerlink-router", component_name="PeerLink Router",
        metric="p95_latency", claimed=120.0, measured=134.7, unit="ms",
        tolerance=5.0, test_id="latency-regression-2026-12-13",
        environment="Windows 11 / Python 3.12 / local",
        source="artifacts/latency-run.json",
        raw={"sample_count": 1000, "p95_ms": 134.7, "runner_exit_code": 0},
    ))
    print(result["verdict"], result["event_hash"])

For direction=absolute (default), absolute difference must be within tolerance. For higher, measured must meet or exceed claim within tolerance. For lower, measured must be at or below claim within tolerance. Missing claim or measurement yields ABSTAIN, never PASS.

## API

- GET /api/health — API and hash-chain integrity.
- GET /api/components — component inventory and verdict counts.
- GET /api/evidence?limit=500 — latest observations and raw payloads.
- GET /api/evidence?component_id=peerlink-router — component evidence.
- GET /api/history?component_id=peerlink-router — verdict history.

## Integrity and limits

- Evidence and verdict rows are append-only at the SQLite layer (update/delete triggers).
- Payloads and computed verdict fields are canonicalized and SHA-256 hashed; event hashes chain to the previous event. verify_chain() recomputes the verdict and detects altered or missing verdict rows.
- Verdicts are deterministic comparisons, not proof that a measurement instrument or test runner is trustworthy. source, test_id, environment and raw are caller-supplied provenance and require independent authentication.
- Hash chaining is tamper-evident, not a digital signature or protection against an attacker who can rewrite the database and recompute the entire chain. Back up the DB and export signed checkpoints for stronger custody.
- This first version is a read-only visualization. Ingestion is via the Python API; no unauthenticated browser write endpoint is exposed.
- No real component status is asserted until evidence is ingested.

## Tests

    python -m unittest src.evidence_dashboard.test_ledger -v

Tests cover tolerance boundaries, directional comparisons, missing-data abstention, invalid numeric inputs, history/raw payload retrieval, append-only enforcement, hash-chain tamper detection, and the empty-ledger state.
