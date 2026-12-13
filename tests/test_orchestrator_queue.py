import threading
import time
import pytest
from orchestrator import LeaseLost, QueueError, TaskOrchestrator


@pytest.fixture
def queue(tmp_path):
    return TaskOrchestrator(str(tmp_path / "jobs.sqlite"), lease_seconds=.15,
                            worker_timeout=1, retry_base_seconds=.01,
                            retry_max_seconds=.03, aging_interval=.02)


def test_claim_complete_and_audit(queue):
    queue.register_worker("w1")
    jid = queue.enqueue({"x": 1})
    job = queue.claim("w1")
    assert job and job.job_id == jid and job.attempt_id
    queue.complete(jid, job.attempt_id, {"ok": True})
    assert queue.get_job(jid).state == "succeeded"
    assert queue.audit(jid)[-1]["event_type"] == "job.succeeded"


def test_retry_has_new_attempt_and_dead_letter_can_be_requeued(queue):
    queue.register_worker("w1")
    jid = queue.enqueue({"x": 1}, max_attempts=2)
    first = queue.claim("w1")
    assert queue.fail(jid, first.attempt_id, "transient") == "queued"
    time.sleep(.02)
    second = queue.claim("w1")
    assert second.attempt_id != first.attempt_id
    assert queue.fail(jid, second.attempt_id, "permanent") == "dead_lettered"
    assert queue.dead_letters()[0]["job_id"] == jid
    assert queue.requeue_dead_letter(jid, max_attempts=1)


def test_watchdog_recovers_expired_lease_and_fences_old_attempt(queue):
    queue.register_worker("w1")
    jid = queue.enqueue({"x": 1})
    job = queue.claim("w1")
    time.sleep(.17)
    assert queue.watchdog()["recovered"] == 1
    with pytest.raises(LeaseLost):
        queue.complete(jid, job.attempt_id)


def test_concurrent_claim_has_one_winner(queue):
    queue.register_worker("w1")
    queue.register_worker("w2")
    queue.enqueue({"x": 1})
    barrier, results = threading.Barrier(3), []
    def run(worker):
        barrier.wait()
        results.append(queue.claim(worker))
    a = threading.Thread(target=run, args=("w1",))
    b = threading.Thread(target=run, args=("w2",))
    a.start(); b.start(); barrier.wait(); a.join(); b.join()
    assert sum(x is not None for x in results) == 1


def test_enqueue_idempotency_and_worker_liveness(queue):
    queue.register_worker("w1")
    first = queue.enqueue({"v": 1}, idempotency_key="same")
    assert queue.enqueue({"v": 2}, idempotency_key="same") == first
    assert queue.heartbeat_worker("w1")
    assert not queue.heartbeat_worker("missing")
    with pytest.raises(QueueError):
        queue.claim("missing")


def test_priority_aging_prevents_starvation(queue):
    queue.register_worker("w1")
    old = queue.enqueue({"name": "old"}, priority=0)
    time.sleep(.05)
    queue.enqueue({"name": "new"}, priority=1)
    assert queue.claim("w1").job_id == old
