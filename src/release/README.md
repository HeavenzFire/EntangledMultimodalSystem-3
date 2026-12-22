# HeavenzFire Release Engineering

Standard-library control plane for SemVer, evidence-derived changelogs, deterministic artifact manifests, detached signatures, verification, and rollback planning.

## Invariants

- Version impact derives from Conventional Commits: feat, fix, !, or BREAKING CHANGE.
- Unknown commit formats remain visible in changelogs but do not silently bump versions.
- Manifests contain sorted relative paths, byte lengths, SHA-256, Git commit, and SOURCE_DATE_EPOCH. No wall-clock time, hostname, or absolute paths.
- Artifact paths must remain inside the declared root and be regular files.
- Signatures are detached. Private keys are operator-managed, never embedded.
- Rollback plans are advisory and non-mutating; irreversible migrations trigger a stop condition.

## Commands

Run from repository root:

```bash
PYTHONPATH=src python -m release.cli bump --current 0.1.0 --from-ref v0.1.0
PYTHONPATH=src python -m release.cli changelog --version 0.2.0 --from-ref v0.1.0 --output CHANGELOG.md

export SOURCE_DATE_EPOCH="$(git show -s --format=%ct HEAD)"
PYTHONPATH=src python -m release.cli manifest --version 0.2.0 --commit "$(git rev-parse HEAD)" --root . --output dist/release-manifest.json dist/*.whl dist/*.tar.gz

# Generate keys outside the repository; never commit the private key.
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:3072 -out release-private.pem
openssl pkey -in release-private.pem -pubout -out release-public.pem
PYTHONPATH=src python -m release.cli sign --manifest dist/release-manifest.json --private-key release-private.pem --signature dist/release-manifest.sig
PYTHONPATH=src python -m release.cli verify --manifest dist/release-manifest.json --root . --public-key release-public.pem --signature dist/release-manifest.sig

PYTHONPATH=src python -m release.cli rollback-plan --previous-tag v0.1.0 --failed-tag v0.2.0 --database-migrations backward-compatible
```

## Reproducible build protocol

1. Start from a clean checkout at an immutable commit.
2. Pin Python, build backend, frontend, and all build dependencies (hashes where supported).
3. Set SOURCE_DATE_EPOCH to the source commit timestamp.
4. Build in a clean, network-restricted environment from the same source archive.
5. Repeat in an independent clean environment and compare artifact SHA-256 values. A manifest alone does not prove reproducibility.
6. Sign only after the independent comparison and policy checks pass.

## Rollback protocol

Freeze promotion, preserve evidence, verify the previous artifact's signature and hashes, assess configuration/API compatibility, classify database migrations, restore or forward-fix data only under an approved runbook, deploy, then run health and data-integrity checks. Never overwrite tags or discard the failed artifact.

## Limitations

This toolkit does not publish packages, create Git tags, mutate production, or claim that SOURCE_DATE_EPOCH alone guarantees reproducibility. The release controller must enforce independent rebuild comparison, protected approvals, artifact retention, and key custody. The repository's existing PyPI workflow is separate and must be reviewed before automated publication.
