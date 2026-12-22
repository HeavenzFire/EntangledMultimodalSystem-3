# HeavenzFire Data Portability Contract (Agent 51)

## Goals

Customers must be able to export, inspect, independently store, validate, and
restore state without a HeavenzFire-hosted service or proprietary reader.
Exports contain customer state only. This package performs no network access,
telemetry, or application-database writes.

## Formats

All formats are UTF-8 and contain the same logical three-part envelope:

- **JSON** (`.hfstate.json`): one self-describing document.
- **JSON Lines** (`.hfstate.jsonl`): exactly three ordered records named
  `manifest`, `state`, and `integrity`; each line is ordinary JSON.
- **ZIP** (`.hfstate.zip`): an ordinary ZIP containing exactly
  `manifest.json`, `state.json`, and `integrity.json`.

The top-level state must be a JSON object. Nested objects, arrays, strings,
booleans, finite numbers, and null are preserved. Unknown application-level
state keys are preserved; unknown envelope or manifest keys are rejected.

## Schema and integrity

The machine-readable JSON Schema is `src/portability/schema.json`.
Schema version `1.0.0` is the first supported version. The manifest includes
a stable schema identifier, semantic schema version, timezone-aware RFC 3339
export timestamp, and producer name/version.

Integrity uses SHA-256 over UTF-8 canonical state JSON: lexicographically
sorted keys, no insignificant whitespace, direct Unicode, and no NaN/infinity.
The lowercase hexadecimal digest detects modification but is not a signature,
authenticity proof, encryption, or access control.

## Validation and restore safety

`validate_export(data, format=None)` validates without side effects and returns
a detached state snapshot. `import_state` is the import-oriented equivalent.
Persist the returned state only inside the application's atomic transaction.
Never mutate live state while parsing or validating. A validation exception
means no state has been applied.

Validation rejects duplicate JSON keys, malformed UTF-8, non-finite numbers,
unsupported schema versions, invalid timestamps, bad checksums, unexpected ZIP
members, encrypted ZIP members, and oversized inputs. Limits: 64 MiB per import,
32 MiB per ZIP member, and 128 levels of JSON nesting.

## API

```python
from src.portability import export_state, import_state

snapshot = {"preferences": {"theme": "dark"}, "records": [{"id": "a1"}]}
blob = export_state(snapshot, format="zip",
                    producer={"name": "MyApp", "version": "4.2"})
validated = import_state(blob, format="zip")

# Apply only after validation, within the application's atomic transaction.
with database.transaction():
    database.replace_state(validated)
```

Pass `exported_at` explicitly for byte-identical reproducible exports. The
default timestamp is current UTC. ZIP member timestamps are fixed.

## Compatibility policy

- Patch releases may fix validation defects without changing the contract.
- Any breaking envelope or interpretation change requires a new schema version
  and an explicit migration specification.
- Unknown keys inside `state` must survive round trips.
- Migrations must be deterministic, fixture-tested, and must not alter originals.
- Version 1.0.0 rejects unknown envelope fields rather than silently guessing.

## Security and operations

Treat imports as untrusted input. Validate first, keep independent backups, and
record the schema version used for each restore. This module is local-only and
has no telemetry or network dependency. Encrypt sensitive backups at the
storage layer when required.

## Test command

```bash
python -m pytest tests/test_portability.py -q
```
