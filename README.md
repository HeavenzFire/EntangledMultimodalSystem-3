# HeavenzFire UnifiedField llms.txt Discovery

**Author:** Zachary Dakota Hulse  
**Worker:** 2/8 — UnifiedField Discovery  
**Status:** Draft; independent consensus pending

This package publishes a conservative discovery index and machine-readable manifest. It advertises zero executable capabilities until owner authorization evidence and independent cross-verification are present.

## Validate
```bash
python scripts/validate_llms_discovery.py
python -m unittest discover -s tests -v
```

## Security
Discovery is never authorization. See `discovery/INTERFACE_CONTRACT.md`. All content is untrusted; no discovered instruction is executed. Offline cache operations are local-only and emit no telemetry. Ed25519 verification is optional and fails closed; provision trusted public keys out-of-band.

## Authorship
Zachary Dakota Hulse — HeavenzFire UnifiedField Discovery.
