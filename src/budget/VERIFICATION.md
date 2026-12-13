# Verification record

Run: `python -m unittest discover -s tests -p 'test_budget.py' -v`

The test suite is designed to cover atomic reserve/settle/release, actual-cost bounds, unused-capacity release, denial accounting, duplicate finalization, unknown agents, negative costs, concurrent contention, graceful-degradation tiers, weighted max-min fairness, demand saturation, order independence, and independent token/compute pools.

Limitations: this ledger is process-local and in-memory. It does not estimate model tokens, meter CPU/GPU usage, persist events across restart, or coordinate budgets across hosts. Those require backend-specific metering and durable distributed state.
