import unittest

from src.heavenzfire.zero_quota_foreman import (
    EVENT_SCHEMA,
    GateDecision,
    Ledger,
    TaskRequest,
    TaskState,
    ZeroQuotaForeman,
)


def make_task(task_id="t1", estimate=None, role="builder", mode="local"):
    if estimate is None:
        estimate = {"cpu": 3}
    return TaskRequest(
        task_id=task_id,
        worker_role=role,
        payload={"change": "small"},
        estimate=estimate,
        execution_mode=mode,
    )


class ZeroQuotaForemanTests(unittest.TestCase):
    def setUp(self):
        self.foreman = ZeroQuotaForeman(
            {"cpu": 10, "memory": 100},
            lambda item: {"output": item.task_id, "usage": {"cpu": 2}},
        )

    def test_admit_run_and_charge_actual_usage(self):
        admitted = self.foreman.submit(make_task())
        self.assertEqual(admitted.decision, GateDecision.ALLOW)
        self.assertEqual(self.foreman.available["cpu"], 7)
        result = self.foreman.run_next()
        self.assertEqual(result["state"], "succeeded")
        self.assertEqual(self.foreman.available["cpu"], 8)
        self.assertEqual(self.foreman.states["t1"], TaskState.SUCCEEDED)

    def test_insufficient_budget_is_denied_without_queueing(self):
        admission = self.foreman.submit(make_task(estimate={"cpu": 11}))
        self.assertEqual(admission.decision, GateDecision.DENY)
        self.assertEqual(self.foreman.available["cpu"], 10)
        self.assertIsNone(self.foreman.run_next())

    def test_abstain_is_not_promoted_to_allow(self):
        foreman = ZeroQuotaForeman(
            {"cpu": 5},
            lambda _: None,
            policy=lambda _: GateDecision.ABSTAIN,
        )
        result = foreman.submit(make_task(estimate={"cpu": 1}))
        self.assertEqual(result.state, TaskState.ABSTAINED)
        self.assertEqual(foreman.available["cpu"], 5)

    def test_deny_policy_blocks_task(self):
        foreman = ZeroQuotaForeman(
            {"cpu": 5},
            lambda _: None,
            policy=lambda _: GateDecision.DENY,
        )
        result = foreman.submit(make_task(estimate={"cpu": 1}))
        self.assertEqual(result.state, TaskState.DENIED)

    def test_policy_exception_fails_closed(self):
        def broken_policy(_):
            raise RuntimeError("policy unavailable")

        foreman = ZeroQuotaForeman({"cpu": 5}, lambda _: None, policy=broken_policy)
        result = foreman.submit(make_task(estimate={"cpu": 1}))
        self.assertEqual(result.decision, GateDecision.ABSTAIN)
        self.assertEqual(result.state, TaskState.ABSTAINED)

    def test_boolean_policy_result_abstains(self):
        foreman = ZeroQuotaForeman(
            {"cpu": 5},
            lambda _: None,
            policy=lambda _: True,
        )
        result = foreman.submit(make_task(estimate={"cpu": 1}))
        self.assertEqual(result.decision, GateDecision.ABSTAIN)
        self.assertEqual(result.state, TaskState.ABSTAINED)

    def test_duplicate_ids_are_denied(self):
        self.foreman.submit(make_task())
        self.assertEqual(
            self.foreman.submit(make_task()).decision,
            GateDecision.DENY,
        )

    def test_invalid_role_and_negative_budget_are_denied(self):
        invalid_role = self.foreman.submit(make_task("bad-role", role="boss"))
        invalid_budget = self.foreman.submit(
            make_task("bad-budget", estimate={"cpu": -1})
        )
        self.assertEqual(invalid_role.decision, GateDecision.DENY)
        self.assertEqual(invalid_budget.decision, GateDecision.DENY)

    def test_executor_failure_releases_entire_reservation(self):
        def broken_executor(_):
            raise RuntimeError("executor failed")

        foreman = ZeroQuotaForeman({"cpu": 10}, broken_executor)
        foreman.submit(make_task(estimate={"cpu": 4}))
        self.assertEqual(foreman.run_next()["state"], "failed")
        self.assertEqual(foreman.available["cpu"], 10)

    def test_overrun_fails_closed_and_releases_reservation(self):
        foreman = ZeroQuotaForeman(
            {"cpu": 10},
            lambda _: {"usage": {"cpu": 9}},
        )
        foreman.submit(make_task(estimate={"cpu": 4}))
        self.assertEqual(foreman.run_next()["state"], "failed")
        self.assertEqual(foreman.available["cpu"], 10)

    def test_online_mode_is_rejected(self):
        result = self.foreman.submit(make_task(mode="online"))
        self.assertEqual(result.decision, GateDecision.DENY)

    def test_ledger_hash_chain_verifies_and_detects_tampering(self):
        ledger = Ledger()
        ledger.append("task.admitted", "x", {"schema": EVENT_SCHEMA})
        ledger.append("task.started", "x", {})
        self.assertTrue(ledger.verify())
        ledger.events[0]["details"]["schema"] = "tampered"
        self.assertFalse(ledger.verify())

    def test_fifo_order_and_all_worker_roles(self):
        seen = []
        foreman = ZeroQuotaForeman(
            {"cpu": 10},
            lambda item: seen.append(item.task_id) or {},
        )
        roles = ("builder", "tester", "adversary", "documenter")
        for role in roles:
            result = foreman.submit(make_task(role, {"cpu": 1}, role))
            self.assertEqual(result.decision, GateDecision.ALLOW)
        for _ in roles:
            foreman.run_next()
        self.assertEqual(seen, list(roles))


if __name__ == "__main__":
    unittest.main()
