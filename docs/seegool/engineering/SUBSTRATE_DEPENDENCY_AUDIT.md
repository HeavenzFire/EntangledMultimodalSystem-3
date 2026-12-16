# Seegool substrate and dependency audit — initial baseline

**Owner / attribution:** Zachary Dakota Hulse (HeavenzFire)
**Worker:** W01 Sovereign Search
**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`
**Branch:** `seegool/w01-search-zachary-dakota-hulse`
**Audit status:** repository-file inspection only; no local checkout or CI execution performed by this audit.

## Verified repository facts

- Python configuration exists at root (`pyproject.toml`); root `requirements.txt` contains a broad mixed-purpose dependency set.
- JavaScript tooling exists at root (`package.json`) with webpack, Jest, TypeScript, Express, Three.js, and related packages.
- No root `Cargo.toml`, `go.mod`, or `Makefile` was found by direct path lookup. This does not prove those tools are absent from nested directories.
- `.github/workflows/ci.yml` exists. Its push filters include `main` and `feature/*`, not the W01 branch namespace. Its test command targets all tests with coverage configured for `core`; dependency installation references `requirements-test.txt`. These assumptions need validation against the repository tree.
- The root Python manifest repeats/conflicts lower bounds for `tokenizers`, `accelerate`, `cryptography`, `dask`, `ray`, `sympy`, `scipy`, `prometheus-client`, and `structlog`. It combines scientific, ML, cloud, database, monitoring, audio, and security packages in one install set.
- W01 search core currently imports only Python standard-library modules. Its unit tests use `unittest`.

## W01 dependency decision

Keep the search core standard-library-only. Do not add an external runtime dependency for tokenization, ranking, serialization, storage, HTTP, telemetry, or embeddings until a concrete requirement and threat-model review justify it. Optional integrations must live behind internal interfaces and separate extras/adapters; importing the core must not initialize network clients, telemetry, or cloud SDKs.

## Substrate inventory status

| Substrate | Evidence | Status |
|---|---|---|
| Python | Root `pyproject.toml`, requirements, W01 package | Confirmed |
| JavaScript / TypeScript | Root `package.json` | Confirmed |
| Rust | No root manifest found | Unverified beyond root |
| Go | No root manifest found | Unverified beyond root |
| Browser | Browser/frontend dependencies in package manifest | Partial; runtime contract unverified |
| OS / local hardware | No W01 capability adapter inspected | Not yet inventoried |
| USB / serial / device bridge | Described as intended worker interfaces in W01 architecture | Proposal, not integration evidence |
| MCP / connected apps | Connector interfaces described in architecture | Proposal, not integration evidence |
| Cloud / federated providers | Cloud SDK dependencies appear in root manifest | Packages listed; no W01 provider integration verified |

## Immediate engineering gates

1. Map repository paths and ownership for every language/runtime before consolidating root dependencies.
2. Split dependency manifests by deployable subsystem; pin/lock resolved versions and record hashes.
3. Generate an SBOM and vulnerability report from an actual reproducible environment.
4. Establish per-substrate contract tests and capability/permission declarations.
5. Verify CI triggers, install inputs, package discovery, and test paths by running the actual workflow.
6. Keep external actions and packages explicit, reviewed, and replaceable. An internal wrapper does not make an integration in-house.

## Security and privacy constraints

- No secret material in source, fixtures, logs, indexes, or evidence events.
- No ambient device discovery or access; require explicit capability grants.
- No outbound traffic or telemetry from the W01 core.
- Preserve provenance, ACL decisions, revocation, and deletion semantics across adapters.
- Treat connector payloads as untrusted input; enforce size/time limits and validate schemas at boundaries.

## Evidence discipline

This document records inspected manifests and workflow text only. It does not claim a full repository tree scan, dependency resolution, SBOM generation, vulnerability scan, test execution, CI success, or live substrate connectivity. Each requires separate evidence.
