# Agent 20 — GitHub Automation

Agent 20 is a fail-closed, read-only governance auditor for GitHub pull requests. It reports PR stack dependencies/cycles, overlapping file scope, stale head commits, behind-base drift, dirty or unknown mergeability, required-check status, independent review thresholds, and branch-protection/ruleset gaps. It deliberately has no merge, approve, push, or repository-write API.

## Run offline against a captured API snapshot

```bash
python src/github-automation/cli.py --snapshot snapshot.json --output report.json
```

## Run against GitHub

Set GITHUB_TOKEN (or GH_TOKEN) with read-only repository, pull-request, checks, and administration read permissions, then:

```bash
python src/github-automation/cli.py --repo HeavenzFire/EntangledMultimodalSystem-3 --output agent20-report.json
```

The live collector only performs HTTP GET requests. A 403 on branch-protection reads is represented as PROTECTION_UNVERIFIED, not silently treated as protected or unprotected. Required checks are bound to the PR head SHA. Missing evidence, unknown mergeability, failing checks, insufficient independent approvals, unconfigured CI gates, and repository protection gaps fail closed.

## Policy

- No auto-merge, no merge API, no write token requirement.
- Green optional checks do not substitute for configured required checks.
- success and neutral are accepted conclusions only for a configured required check; skipped, missing, queued, in-progress, and failing checks block.
- Stale threshold defaults to 30 days (--stale-days).
- Dependency syntax recognized in PR bodies: Depends on #N, Stacked on #N, Requires #N; a PR whose base branch is another open PR head branch is also inferred as stacked.
- The report is advisory. It never changes GitHub state.

## Tests

```bash
python -m pytest -q tests/github-automation
```

The focused suite tests clean, failed, missing, dirty, unknown, stale, behind-base, dependency-cycle, unreadable-protection, absent-head-SHA, review-state, and ruleset-target cases. File overlap is reported as a review warning rather than asserted to be a duplicate. Live branch-protection inspection requires an installation/token with the relevant administration read permission.
