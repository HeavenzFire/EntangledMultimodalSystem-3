import unittest

from sophia_environment.runtime import Gate, SOPHIA_OWNER
from sophia_environment.service_workers import ServiceWorkerPool


class ServiceWorkerPoolTests(unittest.TestCase):
    def setUp(self):
        self.pool = ServiceWorkerPool()

    def tearDown(self):
        if not self.pool.status()["closed"]:
            self.pool.close()

    def test_starts_sixteen_distinct_persistent_workers(self):
        status = self.pool.status()
        self.assertEqual(self.pool.size, 16)
        self.assertEqual(status["workers_started"], 16)
        self.assertEqual(status["workers_alive"], 16)
        self.assertFalse(status["network_enabled"])
        self.assertFalse(status["shell_enabled"])

    def test_role_routed_task_returns_provenance(self):
        result = self.pool.run(
            "validate-json", {"owner": SOPHIA_OWNER, "ok": True},
            worker_id="mini-06",
        )
        self.assertEqual(result.worker_id, "mini-06")
        self.assertEqual(result.role, "test")
        self.assertTrue(result.result["valid"])

    def test_cross_verification_uses_three_distinct_reviewers(self):
        result = self.pool.cross_verify({"value": [1, 2, 3], "nested": {"text": "λ\\n"}})
        self.assertEqual(result.decision, Gate.ALLOW)
        self.assertEqual(result.consensus, "unanimous")
        self.assertEqual(result.worker_ids, ("mini-14", "mini-15", "mini-16"))
        self.assertEqual(len(set(result.worker_ids)), 3)
        self.assertEqual(result.algorithms, ("stdlib-json", "recursive-json", "streaming-json"))
        self.assertEqual(len(set(result.algorithms)), 3)
        self.assertEqual(len(result.digest), 64)

    def test_copy_test_repeat_quality_gate(self):
        source = {"nested": {"value": 7}}
        result = self.pool.copy_test_repeat(source, repeats=3)
        self.assertEqual(source["nested"]["value"], 7)
        self.assertEqual(result["artifact"]["nested"]["value"], 7)
        self.assertEqual(result["quality_gate"], Gate.ALLOW)
        self.assertEqual(result["repeats"], 3)
        self.assertTrue(all(c.decision == Gate.ALLOW for c in result["checks"]))

    def test_snapshots_payloads_and_rejects_non_json_input_synchronously(self):
        payload = {"nested": {"value": 1}}
        future = self.pool.submit("copy", payload, worker_id="mini-05")
        payload["nested"]["value"] = 2
        self.assertEqual(future.result(timeout=5).result["nested"]["value"], 1)
        with self.assertRaises(TypeError):
            self.pool.submit("copy", {"not-json": object()}, worker_id="mini-05")

    def test_rejects_unsupported_operations_and_unknown_workers(self):
        with self.assertRaises(ValueError):
            self.pool.submit("shell", "whoami", worker_id="mini-01")
        with self.assertRaises(KeyError):
            self.pool.submit("digest", {}, worker_id="not-a-worker")

    def test_rejects_duplicate_cross_verification_workers(self):
        with self.assertRaises(ValueError):
            self.pool.cross_verify({}, worker_ids=("mini-14", "mini-14", "mini-16"))

    def test_close_stops_all_workers_and_rejects_new_tasks(self):
        self.pool.close()
        status = self.pool.status()
        self.assertEqual(status["workers_alive"], 0)
        self.assertTrue(status["closed"])
        with self.assertRaises(RuntimeError):
            self.pool.submit("digest", {}, worker_id="mini-01")

    def test_invalid_repeat_bounds_fail_closed(self):
        with self.assertRaises(ValueError):
            self.pool.copy_test_repeat({}, repeats=0)


if __name__ == "__main__":
    unittest.main()
