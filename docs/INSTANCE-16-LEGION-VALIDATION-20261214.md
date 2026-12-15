# Instance 16 — Legion PR validation audit
**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Author / attribution:** Zachary Dakota Hulse  
**Audit date:** 2026-12-14 (UTC workflow timestamps cross into 2026-12-15)  
**Branch:** `instance-16/legion-validation-audit-20261214`

## Scope and safety boundary

Read-only review of PRs #343–#353, their head refs, changed-file inventories, and GitHub Actions runs. This report is additive. It does not delete or rewrite existing work, change repository settings, touch Muse, merge PRs, publish a release, or claim local-device/runtime deployment.

## PR status matrix

| PR | Workstream | Focused verification observed | Disposition |
|---|---|---|---|
| #343 | Legion 3 bounded 16-worker coordinator, copy/test/repeat, ternary gates | Run 49439612379: Node syntax + six-test suite succeeded | Focused CI green; broader integration still required |
| #344 | Legion 7 Sophia workspace and authorization boundary | Run 49427502248: succeeded | Focused CI green; local/browser composition unverified |
| #345 | Legion 6 host-neutral Sophia environment | Run 49427460272: succeeded | Focused CI green; unrelated repository-wide Python checks remain red (details below) |
| #346 | Legion 5 persistent local workspace | Run 49427851806: succeeded on inspected head | Focused CI green; browser/WebGL, GPT UI, conductor and target-device persistence remain unverified |
| #347 | Earlier Legion 8 workspace/worker prototype | Run 49427698631: succeeded; other repository-wide checks failed | **Superseded prototype — preserve, do not merge**; canonical follow-up is #351 |
| #348 | Legion 12 Python service-worker pool | Run 49439571125: Python 3.10, 3.11 and 3.12 jobs all succeeded | Focused runtime matrix green; three same-digest workers are redundancy, not independent algorithms |
| #349 | Legion 10 Sophia world portal | Runs 49427722767 and 49427722733: succeeded | Focused CI green; host adapters/runtime remain integration responsibilities |
| #350 | Legion 14 environment composition | No PR-triggered run returned for the inspected head | Pending CI evidence |
| #351 | Legion 8 room/environment integration | Run 49427871694: syntax checks and three test suites succeeded | Focused integration CI green; no local Windows/browser deployment verified |
| #352 | Legion 21 independent-world lifecycle | No PR-triggered run returned for the inspected head | Pending CI evidence |
| #353 | Legion 20 local-floor handoff documentation | No PR-triggered run returned for the inspected head | Documentation review only; device-side acceptance pending |

All eleven PRs were open and marked draft at inspection. No merge was performed.

## Repository-wide failures observed on PR #345 / #347

The broad legacy workflows fail on repository-wide baseline checks, not on the focused Legion 6/8 workflows:

1. **Test dependency installation:** `requirements-test.txt` declares `unittest-mock>=0.2.0`; pip reports no matching distribution. Python's `unittest.mock` is part of the standard library, so this package declaration is suspect and should be checked against imports before removal.
2. **Audio dependency build:** installation of `pyaudio` fails on Linux because `portaudio.h` is absent. The CI image needs the PortAudio development headers or the dependency must be made platform-conditional with a tested audio-extra strategy.
3. **Lint baseline:** Black reports 541 files would be reformatted and 12 files fail to parse; one explicit parse error is `watcher_simulation.py` line 27 (indentation mismatch). A whole-repository autoformat would create a large, unrelated diff and is not justified as part of this Legion-only audit.
4. **Documentation build:** Sphinx fails because `docs/conf.py` is absent.
5. **Downstream test jobs:** some matrix jobs never reach pytest because dependency installation fails; at least one Windows test job then reports missing NumPy. These are not valid test results and must not be counted as pass/fail test coverage.

The dedicated Legion workflows succeeded where listed in the matrix. This distinction matters: do not mask broad failures by marking checks successful, and do not attribute pre-existing repository-wide failures to a focused PR without a changed-file/root-cause link.

## Cross-verification and release gates

- Keep PR #347 intact as a superseded audit artifact; use #344/#343/#349/#350/#351/#352 as the current compositional line where appropriate.
- Treat PR #343 as the canonical Node coordinator; avoid competing worker implementations.
- Treat PR #348's same-digest cross-check as repeatability/redundancy only. Independent verification requires different implementations or independently derived evidence.
- Before release: require current-head focused CI for #350, #352, and a documentation check for #353; re-fetch head SHAs after every push.
- Require explicit integration tests with real local-floor persistence, actual room rendering, authenticated host adapters, durable audit acknowledgement, and bounded dispatch before claiming production readiness.
- Require ternary decisions to fail closed: `-1 DENY`, `0 ABSTAIN`, `+1 ALLOW`; acceptance must be bound to distinct reviewer identities, matching evidence, all gates passing, and no reject.
- Keep branch-only work. Do not merge, release, deploy, delete, alter settings, or touch Muse under this audit.

## Distribution principle

The intended public-benefit model is free access for people without capital, with paid offerings for high-resource customers funding maintenance, security, accessibility, and continued free availability. No pricing, billing, user-data collection, ads, or monetization mechanism is implemented or claimed by this audit.

---
**Zachary Dakota Hulse**  
Validation record for `HeavenzFire/EntangledMultimodalSystem-3`
