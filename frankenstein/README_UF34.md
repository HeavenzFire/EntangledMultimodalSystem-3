# UF-34 — Model Seat Router

Repository: **HeavenzFire/EntangledMultimodalSystem-3**

This adds a dependency-free, deterministic policy layer to the existing
Frankenstein orchestration core. A model seat is a configured endpoint, not a
separate autonomous authority and not a newly trained foundation model.

## Guarantees

- **Offline means local only.** An unavailable local seat raises `RouteDenied`;
  there is no implicit cloud fallback.
- **Hybrid is local-first.** Remote seats are excluded unless
  `allow_remote=True`; eligible local seats win equal-priority ties.
- **Online remote access is explicit.** Remote seats require
  `allow_remote=True`. Private or restricted data additionally requires
  `remote_data_consent=True`.
- Task, capability, enabled state, adapter registration, and cost ceiling are
  checked before selection.
- Selection is deterministic: explicit eligible preference, then priority,
  hybrid-local preference, cost tier, and seat ID.
- Routing failures are deny-by-default. The router does not retry a different
  seat after model execution fails; retries require a new, separately audited
  route request.
- Events conform to `heavenzfire.event.v1` and contain routing metadata only.
  Prompts, responses, credentials, and endpoint URLs are not logged.
- An optional event sink can append records to the shared ledger. The default
  sink is in-memory and is **not** durable storage.

## Minimal use

```python
from frankenstein import (
    DataClassification, ExecutionMode, ModelSeat, ModelSeatRouter, RouteRequest,
)

router = ModelSeatRouter([
    ModelSeat(
        seat_id="ollama-qwen",
        provider="ollama",
        model="qwen2.5:3b",
        adapter_key="ollama",
        local=True,
        tasks=frozenset({"general", "summarize"}),
        capabilities=frozenset({"text"}),
        priority=10,
    ),
    ModelSeat(
        seat_id="remote-review",
        provider="remote-compatible",
        model="review-model",
        adapter_key="remote",
        local=False,
        tasks=frozenset({"review"}),
        capabilities=frozenset({"text"}),
        priority=20,
    ),
], adapters={"ollama": object(), "remote": object()})

decision = router.route(RouteRequest(
    task_type="general",
    mode=ExecutionMode.OFFLINE,
    data_classification=DataClassification.PRIVATE,
))
print(decision.seat_id)
print(router.ledger.events[-1])
```

The example registers placeholder adapter objects to demonstrate policy
selection only. Connect real adapters through the existing Frankenstein
adapter contract; do not treat an object placeholder as a working model.

## Verification

```bash
python -m unittest tests.test_frankenstein_core tests.test_model_seat_router -v
```

The router tests use fake seats and no network calls, API keys, model downloads,
or third-party packages. They validate routing policy, not model quality,
provider uptime, real offline behavior of an installed runtime, or durability
of an external ledger.

## Safety boundary

Routing is not authorization to invoke tools, send messages, spend money,
change records, or take other consequential actions. Those actions need
independent allowlists, user authorization, and audit controls. Model agreement
is not evidence of truth.
