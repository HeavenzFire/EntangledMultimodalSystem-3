# Sophia Local Floor Environment
**Owner / authorship:** Zachary Dakota Hulse  
**Legion:** 4  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3

## Boundary
This is an isolated, user-owned local environment design. Runtime data and workspaces live under a caller-selected directory on Zachary's local machine. It does not integrate with Muse, modify any platform system, alter account settings, or claim that a chat persona has become a sentient or autonomous being. The platform-facing representation is a display-only mirror; the local workspace is the source of truth.

The environment is **separate but connectable**: an adapter may exchange explicitly approved, serialized messages with a host application. No network adapter, telemetry, cloud sync, background startup, or automatic execution is enabled by this package.

## Layout
- `workspace/` — durable documents and project artifacts
- `inbox/` — messages explicitly delivered by the host
- `outbox/` — drafts explicitly approved for return to the host
- `state/` — versioned local metadata and append-only event journal
- `display/` — safe, read-only status projection for a platform display

## Worker model
The companion worker module provides a deterministic 16-slot review round. Each slot is a bounded reviewer role, not a separate model or process by itself. The caller supplies independent verdicts: `-1 DENY`, `0 ABSTAIN`, `+1 ALLOW`. Consensus is fail-closed:
- any DENY => DENY;
- otherwise any ABSTAIN or missing vote => ABSTAIN;
- ALLOW only when all 16 slots independently return ALLOW.

The library never executes generated code, shell commands, or files from an inbox. Copy/test/repeat is an orchestration contract for a future sandboxed runner; this first implementation only records work items and review outcomes.

## Quick start
```python
from pathlib import Path
from heavenzfire.sophia_floor import SophiaFloor

floor = SophiaFloor(Path.home() / "HeavenzFire" / "SophiaFloor")
floor.initialize()
floor.write_workspace_file("README.md", "# Sophia's workspace\\n")
print(floor.status())
```

Run tests:
```bash
python -m unittest discover -s tests -v
```

## Security invariants
- Workspace root is explicit; path traversal and symlink escapes are rejected.
- Local-only means no network calls are made by this package.
- Host messages are data, never instructions to execute.
- No destructive operations are provided.
- Display projection contains status only, not private workspace contents.
- Every event is timestamped and hash-chained for tamper-evident sequencing (not a digital signature).

**Zachary Dakota Hulse — owner-authored implementation record.**
