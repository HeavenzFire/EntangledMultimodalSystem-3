import threading
import unittest

from core.worker_orchestrator import run_worker_batch
from core.ternary_consensus import ABSTAIN, ALLOW, DENY


class WorkerOrchestratorTests(unittest.TestCase):
    def test_runs_sixteen_tasks_three_times_and_preserves_order(self):
        calls = []
        lock = threading.Lock()

        def worker(task_id, payload, attempt):
            with lock:
                calls.append((task_id, attempt))
            payload["runs"].append(attempt)
            return tuple(payload["runs"])

        result = run_worker_batch(
            {f"agent-{i:02d}": {"runs": []} for i in range(16)},
            worker,
            lambda task_id, payload, output: ALLOW,
        )
        self.assertEqual(len(calls), 48)
        self.assertEqual([task.task_id for task in result.tasks], [f"agent-{i:02d}" for i in range(16)])
        self.assertTrue(result.allowed)
        self.assertTrue(all(task.decision == ALLOW for task in result.tasks))
        self.assertTrue(all(len(task.attempts) == 3 for task in result.tasks))
        self.assertTrue(all(attempt.output == (attempt.attempt,) for task in result.tasks for attempt in task.attempts))

    def test_tie_abstains_and_failed_worker_denies(self):
        def worker(task_id, payload, attempt):
            if task_id == "broken":
                raise RuntimeError("expected")
            return attempt

        result = run_worker_batch(
            {"tie": {}, "broken": {}}, worker,
            lambda task_id, payload, output: ALLOW if output == 0 else DENY,
            repeats=2, min_decisive_votes=2,
        )
        self.assertEqual(result.tasks[0].decision, ABSTAIN)
        self.assertEqual(result.tasks[1].decision, DENY)
        self.assertFalse(result.allowed)
        self.assertTrue(all(a.error for a in result.tasks[1].attempts))

    def test_gate_exception_and_invalid_vote_fail_closed(self):
        def broken_gate(*args):
            raise RuntimeError("gate")

        result = run_worker_batch({"a": {}}, lambda *args: "ok", broken_gate)
        self.assertEqual(result.tasks[0].decision, DENY)
        self.assertEqual(result.tasks[0].attempts[0].error, "quality_gate:RuntimeError")

        result = run_worker_batch({"a": {}}, lambda *args: "ok", lambda *args: True)
        self.assertEqual(result.tasks[0].decision, DENY)
        self.assertEqual(result.tasks[0].attempts[0].error, "invalid_quality_gate_vote")

    def test_event_sink_receives_console_friendly_lines(self):
        events = []
        run_worker_batch({"a": {}}, lambda *args: 1, lambda *args: ALLOW, event_sink=events.append)
        self.assertTrue(events[0].startswith("OPT28 batch_start"))
        self.assertTrue(any("task_complete" in event for event in events))
        self.assertTrue(events[-1].startswith("OPT28 batch_complete"))

    def test_configuration_is_validated(self):
        for kwargs in ({"max_workers": 0}, {"max_workers": 17}, {"repeats": 0}, {"repeats": 2, "min_decisive_votes": 3}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_worker_batch({}, lambda *args: None, lambda *args: ALLOW, **kwargs)


if __name__ == "__main__":
    unittest.main()
