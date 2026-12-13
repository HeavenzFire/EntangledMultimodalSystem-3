# Agent resource budgeting

- Reserve a maximum token/compute cost before dispatch.
- If denied, use the returned degradation tier: FULL, REDUCED, MINIMAL, or ABSTAIN.
- Settle with measured actual usage; unused reservation is released.
- Release reservations on cancellation/failure.
- Every reservation is finalized exactly once; over-reservation and concurrent overcommit are rejected atomically.
- FairShareAllocator provides deterministic weighted max-min allocations. Token and compute dimensions are allocated independently.

Compute units are caller-defined normalized work units, not a claim that unlike hardware is directly comparable. Production adapters must calibrate units per backend and pass measured usage. This implementation is in-memory and process-local; it does not survive restarts or coordinate across hosts.
