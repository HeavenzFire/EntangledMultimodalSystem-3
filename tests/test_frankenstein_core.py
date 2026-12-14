"""OPT#27 concurrency tests. Attribution: Zachary Dakota Hulse."""
import threading
import time
import unittest

from frankenstein.core import FrankensteinEngine, MAX_REVIEW_WORKERS, ModelResponse


class Activity:
    def __init__(self):
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()


class FakeAdapter:
    def __init__(self, name, output):
        self.name = name
        self.output = output
        self.calls = []

    def generate(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return ModelResponse("fake-model", self.output, self.name)


class TrackingAdapter(FakeAdapter):
    def __init__(self, name, activity, delay=0.02, fail=False):
        super().__init__(name, name)
        self.activity = activity
        self.delay = delay
        self.fail = fail

    def generate(self, system_prompt, user_prompt):
        with self.activity.lock:
            self.activity.active += 1
            self.activity.max_active = max(self.activity.max_active, self.activity.active)
        try:
            time.sleep(self.delay)
            if self.fail:
                raise RuntimeError("expected test failure")
            return ModelResponse("fake-model", self.output, self.name)
        finally:
            with self.activity.lock:
                self.activity.active -= 1


class FrankensteinEngineTests(unittest.TestCase):
    def test_routes_and_collects_independent_review(self):
        primary = FakeAdapter("local-oss", "Candidate answer")
        reviewer = FakeAdapter("reviewer", "Needs a source.")
        engine = FrankensteinEngine(
            {"local": primary, "review": reviewer},
            {"general": "local", "code": "local"},
            ["review"],
        )
        result = engine.run("Explain this", task_type="code")
        self.assertEqual(result.answer, "Candidate answer")
        self.assertEqual(result.review_status, "completed")
        self.assertEqual(result.reviews[0].critique, "Needs a source.")
        self.assertEqual(len(primary.calls), 1)
        self.assertEqual(len(reviewer.calls), 1)

    def test_review_can_be_disabled(self):
        primary = FakeAdapter("local", "Answer")
        reviewer = FakeAdapter("review", "Critique")
        engine = FrankensteinEngine(
            {"primary": primary, "review": reviewer},
            {"general": "primary"},
            ["review"],
        )
        result = engine.run("Question", request_review=False)
        self.assertEqual(result.review_status, "not_requested")
        self.assertEqual(reviewer.calls, [])

    def test_unknown_adapter_is_rejected(self):
        with self.assertRaises(ValueError):
            FrankensteinEngine(
                {"local": FakeAdapter("local", "ok")},
                {"general": "missing"},
            )

    def test_parallel_reviews_preserve_configured_order(self):
        activity = Activity()
        primary = FakeAdapter("primary", "answer")
        reviewers = [
            TrackingAdapter(f"review-{i}", activity, delay=(15 - i) * 0.001)
            for i in range(15)
        ]
        adapters = {"primary": primary, **{item.name: item for item in reviewers}}
        engine = FrankensteinEngine(
            adapters, {"general": "primary"}, [item.name for item in reviewers]
        )
        result = engine.run("Check this")
        self.assertEqual(
            [item.reviewer for item in result.reviews],
            [item.name for item in reviewers],
        )
        self.assertEqual(result.review_status, "completed")
        self.assertGreater(activity.max_active, 1)

    def test_review_fanout_is_bounded_at_sixteen(self):
        activity = Activity()
        primary = FakeAdapter("primary", "answer")
        reviewers = [TrackingAdapter(f"review-{i}", activity) for i in range(20)]
        adapters = {"primary": primary, **{item.name: item for item in reviewers}}
        engine = FrankensteinEngine(
            adapters, {"general": "primary"}, [item.name for item in reviewers]
        )
        result = engine.run("Check this")
        self.assertEqual(len(result.reviews), 20)
        self.assertLessEqual(activity.max_active, MAX_REVIEW_WORKERS)
        self.assertGreater(activity.max_active, 1)

    def test_one_reviewer_failure_does_not_erase_other_reviews(self):
        activity = Activity()
        primary = FakeAdapter("primary", "answer")
        good = TrackingAdapter("good", activity, delay=0.001)
        bad = TrackingAdapter("bad", activity, delay=0.001, fail=True)
        engine = FrankensteinEngine(
            {"primary": primary, "good": good, "bad": bad},
            {"general": "primary"},
            ["good", "bad"],
        )
        result = engine.run("Check this")
        self.assertEqual(result.review_status, "partial")
        self.assertEqual(result.reviews[0].critique, "good")
        self.assertEqual(result.reviews[1].error, "review_failed:RuntimeError")


if __name__ == "__main__":
    unittest.main()
