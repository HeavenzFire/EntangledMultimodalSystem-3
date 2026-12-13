# Agent 34 — Asset Pipeline

Local-first glTF 2.0 intake, structural validation, explicit license provenance,
SHA-256 content-addressed storage, and opt-in local compression/simplification.

- Validation and ingestion perform no network access.
- Accepts .gltf and .glb; validates GLB headers/chunks, glTF version, local buffer
  references, buffer/view/accessor bounds, and common mesh/node/scene indices.
- External resources must be safe relative paths within the asset directory.
  HTTP, absolute paths, and traversal are rejected.
- Ingestion requires creator and explicit license metadata; optional allow-list
  enforcement is supported. License is never inferred.
- Original bytes are stored at STORE/sha256/HASH_PREFIX/SHA256; provenance is
  stored at STORE/provenance/SHA256.json. Hash objects are immutable.
- Compression and simplification require a locally installed gltf-transform CLI.
  No npx, downloads, or implicit tool installation are invoked.

Example:
  python -m unittest tests.test_asset_pipeline -v

Python API: import validate_gltf, ingest_asset, and run_gltf_transform from
src.assets. The transform adapter produces one simplified derivative (optional)
and a meshopt-optimized output. Multi-level runtime LOD selection and visual
quality thresholds are renderer-specific and are not claimed by this package.
source_uri is recorded only; it is not fetched or independently verified.
