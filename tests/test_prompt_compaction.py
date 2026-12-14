import unittest

from src.unified_field.prompt_compaction import compact_repeated_prose


def whitespace_token_count(text):
    """Test-only deterministic counter; not a model tokenizer."""
    return len(text.split())


class PromptCompactionTests(unittest.TestCase):
    def test_removes_only_exact_duplicate_prose_and_reports_delta(self):
        prompt = (
            "Context sentence\n"
            "Context sentence\n"
            "# Requirements\n"
            "- Keep this list item\n"
            "Unique sentence\n"
        )
        result = compact_repeated_prose(prompt, whitespace_token_count)
        self.assertEqual(
            result.text,
            "Context sentence\n# Requirements\n"
            "- Keep this list item\nUnique sentence\n",
        )
        self.assertEqual(result.metrics.removed_lines, 1)
        self.assertEqual(result.metrics.before_tokens, 13)
        self.assertEqual(result.metrics.after_tokens, 11)
        self.assertEqual(result.metrics.saved_tokens, 2)
        self.assertAlmostEqual(result.metrics.savings_percent, 200 / 13)

    def test_fenced_code_is_preserved_even_when_repeated(self):
        prompt = "Explain\n\n```python\nx = 1\nx = 1\n```\n"
        result = compact_repeated_prose(prompt, whitespace_token_count)
        self.assertEqual(result.text, prompt)
        self.assertEqual(result.metrics.removed_lines, 0)

    def test_disabled_mode_is_measurement_only(self):
        prompt = "Repeat\nRepeat\n"
        result = compact_repeated_prose(
            prompt, whitespace_token_count, enabled=False
        )
        self.assertEqual(result.text, prompt)
        self.assertEqual(result.metrics.before_tokens, 2)
        self.assertEqual(result.metrics.after_tokens, 2)
        self.assertEqual(result.metrics.removed_lines, 0)

    def test_no_duplicate_is_noop(self):
        prompt = "First\nSecond\n"
        result = compact_repeated_prose(prompt, whitespace_token_count)
        self.assertEqual(result.text, prompt)
        self.assertEqual(result.metrics.saved_tokens, 0)

    def test_empty_prompt_has_zero_savings_percentage(self):
        result = compact_repeated_prose("", whitespace_token_count)
        self.assertEqual(result.metrics.savings_percent, 0.0)

    def test_rejects_invalid_token_counter(self):
        with self.assertRaises(ValueError):
            compact_repeated_prose("text", lambda _: -1)
        with self.assertRaises(TypeError):
            compact_repeated_prose("text", None)


if __name__ == "__main__":
    unittest.main()
