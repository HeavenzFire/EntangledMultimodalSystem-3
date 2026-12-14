# UF-14 GitHub automation

## Safety boundaries

- Pull-request validation is read-only and receives no deployment credentials.
- The `workflow_run` recorder does not check out code, consume artifacts, or receive write permissions.
- Deployment and publishing remain separate from validation.
- A failing builder, tester, or adversary worker makes the evidence envelope report failure.
- Dependency changes are proposals; a human review is required before adoption.

## Workers

| Worker | Responsibility |
|---|---|
| Builder | Compile automation tooling and tests |
| Tester | Run deterministic policy unit tests |
| Adversary | Reject dangerous GitHub Actions privilege combinations |
| Documenter | Emit a `heavenzfire.event.v1` JSON evidence artifact |

## Event envelope

The evidence artifact records the repository, ref, commit SHA, workflow run and attempt, actor, trigger, UTC recording time, each worker result, and aggregate status. It contains no credentials or user payloads.

This artifact is a run-scoped evidence record, not a claim of a remotely replicated/shared ledger. A durable cross-instance ledger transport must be separately configured and authenticated.

## Local verification

```sh
python -m unittest discover -s tests -p 'test_automation_audit.py' -v
python scripts/automation_audit.py .github/workflows/ci.yml .github/workflows/cd.yml .github/workflows/uf-14-automation.yml
```
