# OPT#7 evidence — cheapest-capable routing

- Repository: HeavenzFire/EntangledMultimodalSystem-3
- Work branch: fractal/opt7-cheapest-capable-routing-20261214
- Stack base: fractal/opt6-ledger-append-batching-20261214
- Latest authored commit before PR creation: 276cd38b3a7eaaccf8a56da04c7644d57c4b592f
- Scope: additive selector, focused tests, synthetic microbenchmark, documentation, CI.
- Deletions: none.
- Existing files modified: none; six new files added.
- Main branch: not targeted or modified.

## Relationship to sibling work
- OPT#2 PR #324: reuses its privacy-conscious routing principles, but this branch
  does not import or mutate its bounded cache. If composed later, price and
  registry versions must participate in cache invalidation.
- UF-34 PR #321: mirrors offline/hybrid/online and explicit remote-consent
  boundaries; it remains a separate policy-first router until an integration
  contract is reviewed.
- OPT#6: this branch is stacked on the append-batching branch. Its metadata-only
  events are suitable for an injected event sink, but this patch does not claim
  durable persistence or change OPT#6's ledger implementation.

## Claimed vs measured
- Claimed by implementation: deterministic cost-first ranking among eligible
  priced seats; unknown prices excluded; integer micro-USD estimates; hard
  budget cap; no implicit remote fallback; metadata-only events; no auto-retry.
- Tests authored: 11 focused unit tests.
- Local execution: not performed.
- CI execution: pending until GitHub Actions reports a completed run.
- Before/after performance: not yet measured. The included benchmark compares
  synthetic priority-first baseline vs cost-first selector at 128 seats.
- Provider billing, real inference latency, answer quality, and live Ollama /
  UnifiedField integration: not measured.
- The benchmark is not evidence of real provider spend reduction or a production
  speedup; report median and P95 only after observed execution.

## Verification boundary
The benchmark uses synthetic rates and a synthetic registry. Estimated prices
are only as accurate as the registry supplied by the operator. No seat is
treated as zero-cost merely because its price is missing. A preferred seat only
breaks an otherwise equal-cost tie (after HYBRID local preference). This
component selects a seat; it does not invoke adapters or retry after execution
failure.
