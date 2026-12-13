## Agent 20 — Evidence-linked pull request

### Change intent
<!-- What changes, why, and the owning subsystem. -->

### PR stack / dependencies
- [ ] Standalone
- [ ] Stacked on: #
- [ ] Depends on: #
- [ ] No dependency cycle; base branch is intentional.

### Evidence (required)
- Test command:
- Test result (passed / failed / not run):
- CI run URL(s), tied to this exact head SHA:
- Artifact / report URL(s):
- Head SHA verified:

### Verification boundaries
- [ ] Tests exercise real implementation, not only mocks/stubs (explain any exception).
- [ ] Failure paths and adversarial cases covered.
- [ ] Conflicts / stale-base status checked.
- [ ] Required checks and branch protection verified.
- [ ] Claims distinguish measured results from unverified assumptions.

### Risk and rollback
- Risk level:
- Data / security / compatibility impact:
- Rollback procedure:

### Review and merge authorization
- Independent reviewer:
- Outstanding blockers:
- [ ] Human maintainer explicitly authorizes merge.

> A green CI run is evidence, not merge authorization. Dirty, conflicted, stale, unreviewed, or unverifiable PRs must remain unmerged.
