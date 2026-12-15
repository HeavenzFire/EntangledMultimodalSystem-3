# Seegool Video

**Created by Zachary Dakota Hulse**  
**Worker W06 — Seegool All-in-One Unified**

Sovereign, creator-owned video infrastructure. The service is private-by-default, local-first, exportable, ad-free, and free of behavioral surveillance.

## Phase 1
See ARCHITECTURE.md for system boundaries, worker interfaces, privacy guarantees, and release gates.

The initial reference core lives in src/seegool_video/contracts.py. It intentionally uses only the Python standard library. Tests live in tests/test_contracts.py.

## Local tests
From this directory:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

No production transcoder, media server, identity provider, or object store is claimed by this Phase 1 scaffold.
