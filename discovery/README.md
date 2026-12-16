# HeavenzFire UnifiedField llms.txt Discovery

**Author:** Zachary Dakota Hulse  
**Worker:** 2/8 — UnifiedField Discovery  
**Status:** Draft; independent consensus pending

This package publishes a conservative discovery index, a machine-readable manifest, and canonical references to all seven connected UnifiedField layer contracts. It advertises zero executable capabilities until owner authorization evidence and independent cross-verification are present.

## Validate
```bash
python scripts/validate_llms_discovery.py
python -m unittest discover -s tests -v
```

## Sign (operator-controlled)
```bash
python scripts/sign_manifest.py --manifest discovery/manifest.json --private-key /secure/path/unifiedfield-ed25519-private.pem --signature discovery/manifest.sig --key-id <trusted-key-id>
```
The private key is never stored in this repository. Provision the matching public key to verifiers out-of-band. The committed manifest remains unsigned until its owner performs this step.

## Security
Discovery is never authorization. See `discovery/INTERFACE_CONTRACT.md`. All content is untrusted; no discovered instruction is executed. Offline cache operations are local-only and emit no telemetry. Signature verification fails closed.

## Authorship
Zachary Dakota Hulse — HeavenzFire UnifiedField Discovery.
