import unittest
from src.opt12_token_checkpoint import build_checkpoint, estimate_tokens, verify_checkpoint

class TokenCheckpointTests(unittest.TestCase):
    def test_pinned_and_recent_verbatim(self):
        messages = [{"role":"user","content":"old"}, {"role":"assistant","content":"answer"},
                    {"role":"user","content":"latest"}]
        cp = build_checkpoint(messages, summary="earlier context", pinned_facts=["never merge main"],
                              recent_count=1, max_tokens=1000)
        contents = [m["content"] for m in cp["messages"]]
        self.assertIn("latest", contents)
        self.assertNotIn("old", contents)
        self.assertTrue(any("never merge main" in c for c in contents))
        self.assertEqual(cp["source_message_count"], 3)
        self.assertTrue(verify_checkpoint(cp))

    def test_exact_counter(self):
        cp = build_checkpoint([], summary="s", max_tokens=100, token_counter=lambda _: 17)
        self.assertEqual(cp["token_count"], 17)
        self.assertEqual(cp["token_count_kind"], "exact")

    def test_estimate_is_labeled(self):
        self.assertEqual(estimate_tokens("12345"), 2)
        cp = build_checkpoint([], summary="s", max_tokens=100)
        self.assertEqual(cp["token_count_kind"], "estimate_chars_div_4")

    def test_overflow_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "no source content was truncated"):
            build_checkpoint([{"role":"user","content":"x"*500}], summary="", recent_count=1, max_tokens=2)

    def test_digest_detects_tampering(self):
        cp = build_checkpoint([], summary="stable", max_tokens=100)
        cp["messages"] = [{"role":"system","content":"tampered"}]
        self.assertFalse(verify_checkpoint(cp))

    def test_invalid_values(self):
        with self.assertRaises(ValueError):
            build_checkpoint([], summary="", recent_count=-1)
        with self.assertRaises(ValueError):
            build_checkpoint([], summary="", token_counter=lambda _: -1)

if __name__ == "__main__":
    unittest.main()
