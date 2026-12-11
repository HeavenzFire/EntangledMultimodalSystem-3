import unittest

from frankenstein.core import FrankensteinEngine, ModelResponse


class FakeAdapter:
    def __init__(self, name, output):
        self.name = name
        self.output = output
        self.calls = []

    def generate(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return ModelResponse("fake-model", self.output, self.name)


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


if __name__ == "__main__":
    unittest.main()
