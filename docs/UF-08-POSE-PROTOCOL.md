# UF-08 Pose Protocol

Dependency-free pose-event contract for the HeavenzFire Unified Field.

## Guarantees

- **Local-first hybrid operation:** derived pose events are durably appended locally before any remote delivery attempt. Remote unavailability queues events for retry; online delivery is an optional adapter, not a runtime dependency.
- **Shared event contract:** events use `heavenzfire.event.v1` with `event_type=pose.frame`.
- **Consent and minimization:** explicit consent is mandatory; only normalized landmarks and confidence are accepted. Raw camera frames, images, biometric identity inference, and arbitrary purposes are excluded.
- **Validation:** finite normalized coordinates, confidence bounds, unique landmark names, UTC timestamps, payload-size cap, and monotonic per-session sequence numbers.
- **Integrity:** local JSONL ledger is append-only and hash chained; startup verifies ordering and integrity.
- **Delivery semantics:** remote publisher receives stable `event_id` as an idempotency key. Failed delivery is durably queued. Retry is at-least-once, so remote consumers MUST deduplicate by event_id.

## Use

```python
from unified_field.pose_protocol import (
    HybridPoseBridge, Landmark, PoseEventLedger, PoseFrame
)

bridge = HybridPoseBridge(PoseEventLedger("data/pose-events.jsonl"))
receipt = bridge.emit(PoseFrame(
    actor_id="local-session-user",
    session_id="session-001",
    frame_id="frame-0001",
    sequence=0,
    captured_at="2026-12-14T08:00:00Z",
    landmarks=(Landmark("nose", 0.5, 0.25, 0.98),),
    consent_granted=True,
))
# receipt.delivery is queued_offline until an online publisher is configured.
```

Configure a publisher implementing `publish(event)` to replicate events when online.
The adapter must use `event_id` for idempotent ingestion. Call `flush_pending()`
after connectivity returns. The local ledger remains authoritative.

## Tests

```bash
python -m unittest tests.test_pose_protocol -v
```

## Deliberate boundaries

This component validates and transports pose landmarks; it does not perform
camera capture, run a pose-estimation model, identify people, infer health or
emotion, or control safety-critical machinery. Pose estimates are not proof of
identity or intent. Obtain consent before capture and provide a visible stop
control at the camera/application layer. Production deployments should protect
the ledger directory with OS-level access controls and retention/deletion policy.
