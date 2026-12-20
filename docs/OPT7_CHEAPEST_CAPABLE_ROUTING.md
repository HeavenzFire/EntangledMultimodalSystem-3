# OPT#7 — Cheapest-capable routing

## Purpose
Select the lowest *estimated* cost seat among those that satisfy task,
capability, availability, mode, adapter, budget, and consent constraints.
Prices are registry inputs in integer micro-USD per 1,000 input/output tokens.
A missing price is unknown, not free, and is excluded.

## Contract
- Capability and policy filtering happens before price comparison.
- Projected cost is integer arithmetic with ceiling rounding:
  `ceil((input_tokens * input_rate + output_tokens * output_rate) / 1000)`.
- Optional budget is a hard ceiling; no eligible priced seat means DENY.
- OFFLINE never selects remote seats. Remote execution requires explicit
  `allow_remote`; private/restricted remote data additionally requires
  `remote_data_consent`.
- HYBRID prefers local only as a tie-break after projected cost.
- A preferred seat is only a tie-break after cost (and HYBRID local preference);
  it never overrides a cheaper eligible candidate or a policy constraint.
- Remaining ties resolve by priority, then seat ID.
- Selection is not execution. There is no automatic retry/failover.
- Events contain route metadata only, never prompts, responses, credentials,
  identities, or endpoint URLs.

## Integration boundaries
This is an additive selector and does not replace Frankenstein UF-34's
policy-first router or OPT#2's bounded routing cache. A composition root may
adapt the same authorized seat registry and pass explicit prices here. Cache
keys must include registry/policy/pricing versions; revalidate health,
capabilities, consent, and adapter availability on every cache hit. Do not cache
payloads. OPT#6 append-batching remains the persistence layer for event sinks;
this module only emits metadata events and does not alter ledger formats.

## Measurement
Run:
`python -m unittest tests.test_cheapest_capable_router -v`
`python benchmarks/cheapest_capable_routing.py`

The benchmark compares a synthetic priority-first baseline with cost-first
selection across 128 seats. It measures in-process routing overhead only.
It does not prove provider cost savings, end-to-end latency, model quality, or
production benefit. Record actual CI output before claiming test success or
performance improvement.
