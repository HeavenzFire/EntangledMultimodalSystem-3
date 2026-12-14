# Agent 57 — Rights Registry

Agent 57 establishes an auditable rights gate for third-party dependencies and
redistributed assets. It is deliberately fail-closed: an unknown license is
not permission, a package name is not proof of license, and a passing parser is
not a legal opinion.

## What is covered

- Direct Python dependencies declared by `requirements*.txt` files listed in
  `src/rights/registry.json`.
- Direct npm dependencies declared in `package.json` (including development,
  optional, and peer dependencies).
- Image, audio, video, 3D, font, and PDF assets under configured scan roots.
- Per-record source URL, license expression, evidence, reviewer, review date,
  and optional SHA-256 integrity pin.
- CI checks for missing, stale, unreviewed, rejected, or inconsistent records.

The inventory is a declaration of known direct inputs, not a claim that all
transitive dependencies have been enumerated. Lockfiles and generated bundles
must be added to `dependency_sources` or separately audited before release.
GitHub Actions, build plugins, remote fonts, API-delivered media, and runtime
downloads also require explicit review; they are not automatically proven
covered by the local manifest.

## Record approval

For each dependency or asset, replace `NOASSERTION` only after reviewing the
upstream license and the exact version/source actually used. Set
`review_status` to `approved` only when all of the following are present:

- SPDX license expression (or documented `LicenseRef-...` with evidence).
- Canonical upstream/source URL.
- Evidence location (for example, a checked-in license text, upstream license
  file URL, signed permission, or retained written grant).
- Reviewer identity and ISO-8601 review date.
- Any required notice, attribution text, source-offer, or modification notice.

Do not infer a license from repository visibility, package metadata alone,
README badges, a license classifier, or a file extension. Keep proprietary,
unknown, conflicting, or unlicensed materials pending or rejected. No blanket
license in the root LICENSE file overrides a third-party asset's own terms.

## Commands

```bash
PYTHONPATH=src python -m rights.registry check --root .
PYTHONPATH=src python -m rights.registry check --root . --allow-pending
PYTHONPATH=src python -m rights.registry new-case \
  --type takedown --subject "asset path or dependency" \
  --source-url "https://source.example/item" \
  --reason "Describe the rights concern" --contact "requester contact"
```

The strict check returns non-zero for any pending record, absent inventory
entry, stale record, missing asset, or pinned hash mismatch. The initial
repository inventory intentionally marks all dependencies pending because
their licenses have not yet been independently verified. CI is therefore
expected to block compliance until the evidence is supplied; this is a real
gate, not a green-by-default demo.

## Scope and limitations

The checker parses simple PEP 508 name/version requirement lines and package
JSON dependency sections. It skips VCS/URL requirements rather than pretending
to resolve them; add such dependencies as explicit records and extend the
parser before treating them as compliant. It does not resolve transitive
dependency graphs, inspect source-code license headers, identify embedded
media in arbitrary binaries, or make legal determinations. Those remain
required audit work, not silently waived cases.
