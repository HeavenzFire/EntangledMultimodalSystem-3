import copy
import pytest

from heavenzfire.state_replay import (
    CONTRACT, GENESIS_HASH, StateReplayError, make_checkpoint, make_event, replay,
)


def chain():
    first = make_event(
        event_id="123e4567-e89b-42d3-a456-426614174000", sequence=1,
        event_type="state.set", payload={"path": ["family", "status"], "value": "safe"},
        timestamp="2026-12-14T02:00:00-06:00",
    )
    second = make_event(
        event_id="123e4567-e89b-42d3-a456-426614174001", sequence=2,
        event_type="state.increment", payload={"path": ["counters", "verified"], "amount": 1},
        prev_hash=first["event_hash"], timestamp="2026-12-14T02:00:01-06:00",
    )
    return first, second


def test_emits_canonical_event_contract_envelope():
    event = chain()[0]
    assert event["schema"] == CONTRACT
    assert {"event_id", "stream_id", "logical_clock", "producer", "aggregate",
            "correlation_id", "previous_hash", "event_hash"}.issubset(event)


def test_replay_is_deterministic_and_idempotent_from_same_checkpoint():
    events = chain()
    checkpoint = make_checkpoint({"counters": {"verified": 0}})
    a = replay(checkpoint, events)
    b = replay(checkpoint, events)
    assert a == b
    assert a.state == {"counters": {"verified": 1}, "family": {"status": "safe"}}
    assert a.sequence == 2
    assert a.applied_event_ids == tuple(e["event_id"] for e in events)


def test_checkpoint_resume_matches_full_replay():
    first, second = chain()
    initial = make_checkpoint({"counters": {"verified": 0}})
    partial = replay(initial, [first])
    checkpoint = make_checkpoint(
        partial.state, partial.sequence, partial.last_event_hash,
        partial.stream_id, partial.logical_clocks,
    )
    resumed = replay(checkpoint, [second])
    full = replay(initial, [first, second])
    assert resumed.state == full.state
    assert resumed.last_event_hash == full.last_event_hash


def test_delete_and_increment_are_deterministic():
    e1 = make_event(sequence=1, event_type="state.delete", payload={"path": ["obsolete"]})
    e2 = make_event(sequence=2, event_type="state.increment",
                    payload={"path": ["count"], "amount": 2}, prev_hash=e1["event_hash"])
    result = replay(make_checkpoint({"obsolete": True, "count": 1}), [e1, e2])
    assert result.state == {"count": 3}


def test_rejects_event_tampering():
    event = chain()[0]
    event["payload"]["value"] = "forged"
    with pytest.raises(StateReplayError, match="hash mismatch"):
        replay(make_checkpoint({}), [event])


def test_rejects_wrong_predecessor_even_with_recomputed_event_hash():
    event = chain()[0]
    event["previous_hash"] = "0" * 64
    from heavenzfire.state_replay import _digest
    event["event_hash"] = _digest({k: v for k, v in event.items() if k != "event_hash"})
    with pytest.raises(StateReplayError, match="predecessor"):
        replay(make_checkpoint({}), [event])


def test_rejects_sequence_gap_and_reordering():
    first, second = chain()
    with pytest.raises(StateReplayError, match="sequence"):
        replay(make_checkpoint({}), [second])
    with pytest.raises(StateReplayError, match="sequence"):
        replay(make_checkpoint({}), [first, first])


def test_rejects_duplicate_event_ids_even_with_next_sequence():
    first, _ = chain()
    duplicate = make_event(
        event_id=first["event_id"], sequence=2, event_type="state.set",
        payload={"path": ["x"], "value": 1}, prev_hash=first["event_hash"],
        timestamp="2026-12-14T02:00:02-06:00",
    )
    with pytest.raises(StateReplayError, match="duplicate"):
        replay(make_checkpoint({}), [first, duplicate])


def test_rejects_modified_checkpoint():
    checkpoint = make_checkpoint({"balance": 5})
    checkpoint["state"]["balance"] = 500
    with pytest.raises(StateReplayError, match="checksum"):
        replay(checkpoint, [])


@pytest.mark.parametrize("timestamp", ["", "2026-12-14T02:00:00", "not-a-date"])
def test_rejects_invalid_or_naive_timestamps(timestamp):
    event = make_event(sequence=1, event_type="state.set",
                       payload={"path": ["x"], "value": 1}, timestamp=timestamp)
    with pytest.raises(StateReplayError, match="occurred_at"):
        replay(make_checkpoint({}), [event])


def test_rejects_unknown_operation_without_mutating_checkpoint():
    checkpoint = make_checkpoint({"safe": True})
    before = copy.deepcopy(checkpoint)
    event = make_event(sequence=1, event_type="exec.shell", payload={"path": ["safe"]})
    with pytest.raises(StateReplayError, match="unsupported"):
        replay(checkpoint, [event])
    assert checkpoint == before


@pytest.mark.parametrize("amount", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_increment(amount):
    checkpoint = make_checkpoint({"count": 1})
    event = make_event(sequence=1, event_type="state.increment",
                       payload={"path": ["count"], "amount": amount})
    with pytest.raises(StateReplayError, match="non-canonical"):
        replay(checkpoint, [event])


def test_rejects_non_numeric_increment_target():
    checkpoint = make_checkpoint({"count": "one"})
    event = make_event(sequence=1, event_type="state.increment",
                       payload={"path": ["count"], "amount": 1})
    with pytest.raises(StateReplayError, match="target"):
        replay(checkpoint, [event])


def test_rejects_bad_contract_and_extra_fields():
    event = chain()[0]
    event["schema"] = "heavenzfire.event.v0"
    from heavenzfire.state_replay import _digest
    event["event_hash"] = _digest({k: v for k, v in event.items() if k != "event_hash"})
    with pytest.raises(StateReplayError, match="schema"):
        replay(make_checkpoint({}), [event])
    event = chain()[0]
    event["untrusted_extra"] = "must not be ignored"
    with pytest.raises(StateReplayError, match="fields"):
        replay(make_checkpoint({}), [event])


def test_replay_empty_suffix_preserves_checkpoint():
    checkpoint = make_checkpoint({"stable": [1, 2]}, sequence=0)
    result = replay(checkpoint, [])
    assert result.state == {"stable": [1, 2]}
    assert result.sequence == 0
    assert result.last_event_hash == GENESIS_HASH

def test_rejects_logical_clock_regression():
    first, second = chain()
    second["logical_clock"]["counter"] = 1
    from heavenzfire.state_replay import _digest
    second["event_hash"] = _digest({k: v for k, v in second.items() if k != "event_hash"})
    with pytest.raises(StateReplayError, match="logical clock"):
        replay(make_checkpoint({"counters": {"verified": 0}}), [first, second])


def test_rejects_event_from_different_stream():
    event = make_event(sequence=1, event_type="state.set",
                       payload={"path": ["x"], "value": 1}, stream_id="other-stream")
    with pytest.raises(StateReplayError, match="stream_id"):
        replay(make_checkpoint({}), [event])
