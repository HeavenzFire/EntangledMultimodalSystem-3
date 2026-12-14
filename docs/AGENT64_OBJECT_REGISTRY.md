# Agent 64 — Object Registry

## Scope
Durable inventory of room and operational objects: identity, ownership, custodian, provenance, lifecycle, duplicate detection, and loss reconciliation. Standard-library-only Python and SQLite implementation in src/objects/.

## Model
- UUID primary key; optional unique external asset key.
- Descriptive metadata plus optional fingerprint. Fingerprints are non-unique by design so possible clones are reported instead of hidden.
- Owner and custodian are separate fields; custody changes are versioned and audited.
- States: available, reserved, in_use, maintenance, lost, retired.
- Optimistic concurrency: mutations require expected_version and use SQLite BEGIN IMMEDIATE plus conditional updates.
- Append-only event log with a SHA-256 previous-hash chain.

## Transition policy
| From | Permitted next states |
|---|---|
| available | reserved, in_use, maintenance, lost, retired |
| reserved | available, in_use, lost, retired |
| in_use | available, maintenance, lost, retired |
| maintenance | available, in_use, lost, retired |
| lost | available, retired |
| retired | none |

Each transition requires actor, source, reason, and expected version. Invalid edges fail closed.

## Reconciliation
Input is the set of observed object IDs. The report separates missing expected-active IDs, unknown observed IDs, and duplicate non-retired fingerprints. Missing IDs are emitted only when scope_complete=true; incomplete scans cannot imply loss. Reconciliation is report-only and never mutates object state.

## Verification
Run: python -m unittest tests.test_object_registry -v

## Example
~~~python
from src.objects import ObjectRegistry, ObjectState
with ObjectRegistry("data/object-registry.sqlite3") as registry:
    item = registry.register(name="Camera 01", category="equipment", owner="HeavenzFire", custodian="Ops", actor="intake", source="signed-intake", external_key="asset:camera-001")
    item = registry.transition(item.object_id, ObjectState.IN_USE, actor="operator-7", source="checkout-terminal", expected_version=item.version, reason="assigned to room 2")
    report = registry.reconcile([item.object_id], scope_complete=True)
    assert registry.verify_audit_chain()
~~~

## Explicit limitations
The registry records claims by supplied actors; it cannot prove physical identity, ownership, or presence without trusted barcode/RFID/vision evidence. The local hash chain detects edits but is not signed or externally anchored; a privileged attacker could rewrite the database and recompute it. SQLite is single-host oriented. Authentication, authorization, encryption-at-rest, retention controls, signed evidence ingestion, and multi-host deployment are not implemented or claimed.
