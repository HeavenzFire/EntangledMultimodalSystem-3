import json
import unittest
from unittest.mock import patch

from frankenstein.core import FrankensteinEngine, ModelResponse, OpenAICompatibleAdapter


class FakeAdapter:
    def __init__(self, name, output):
        self.name, self.output, self.calls = name, output, []

    def generate(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return ModelResponse("fake-model", self.output, self.name)


class FakeResponse:
    status = 200

    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, limit=-1):
        return self.body[:limit]


class AdapterTests(unittest.TestCase):
    def adapter(self, **kwargs):
        return OpenAICompatibleAdapter("local", "http://127.0.0.1:11434/v1", "qwen2.5:3b", **kwargs)

    def test_engine_routes_and_collects_independent_review(self):
        primary, reviewer = FakeAdapter("primary", "answer"), FakeAdapter("reviewer", "check source")
        engine = FrankensteinEngine({"p": primary, "r": reviewer}, {"general": "p"}, ["r"])
        result = engine.run("question")
        self.assertEqual(result.answer, "answer")
        self.assertEqual(result.review_status, "completed")
        self.assertEqual(result.reviews[0].critique, "check source")

    def test_review_can_be_disabled(self):
        primary, reviewer = FakeAdapter("p", "answer"), FakeAdapter("r", "review")
        result = FrankensteinEngine({"p": primary, "r": reviewer}, {"general": "p"}, ["r"]).run(
            "question", request_review=False)
        self.assertEqual(result.review_status, "not_requested")
        self.assertEqual(reviewer.calls, [])

    def test_unknown_adapter_and_empty_prompt_rejected(self):
        with self.assertRaises(ValueError):
            FrankensteinEngine({"p": FakeAdapter("p", "x")}, {"general": "missing"})
        engine = FrankensteinEngine({"p": FakeAdapter("p", "x")}, {"general": "p"})
        with self.assertRaises(ValueError):
            engine.run(" ")

    def test_loopback_hosts_allowed(self):
        for url in ("http://127.0.0.1:11434/v1", "http://localhost:11434/v1",
                    "http://[::1]:8080/v1"):
            a = OpenAICompatibleAdapter("local", url, "m")
            self.assertTrue(a._endpoint().endswith("/chat/completions"))

    def test_non_loopback_http_rejected(self):
        a = OpenAICompatibleAdapter("remote", "http://192.0.2.8:8080/v1", "m")
        with self.assertRaisesRegex(ValueError, "loopback"):
            a._endpoint()

    def test_remote_https_requires_opt_in(self):
        a = OpenAICompatibleAdapter("remote", "https://models.example/v1", "m")
        with self.assertRaisesRegex(ValueError, "allow_remote_https"):
            a._endpoint()
        b = OpenAICompatibleAdapter("remote", "https://models.example/v1", "m",
                                    allow_remote_https=True)
        self.assertIn("https://models.example/", b._endpoint())

    def test_url_userinfo_query_fragment_rejected(self):
        for url in ("http://u:p@127.0.0.1/v1", "http://127.0.0.1/v1?q=x",
                    "http://127.0.0.1/v1#x"):
            with self.assertRaises(ValueError):
                OpenAICompatibleAdapter("local", url, "m")._endpoint()

    def test_config_bounds(self):
        with self.assertRaises(ValueError):
            self.adapter(timeout_seconds=0)
        with self.assertRaises(ValueError):
            self.adapter(max_tokens=0)

    def test_generate_success_and_payload(self):
        response = FakeResponse(json.dumps({"choices": [{"message": {"content": "hello"}}]}).encode())
        with patch("frankenstein.core.urllib.request.urlopen", return_value=response) as call:
            result = self.adapter().generate("system", "user")
        self.assertEqual(result.content, "hello")
        request = call.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/v1/chat/completions")
        self.assertEqual(json.loads(request.data)["messages"][1]["content"], "user")

    def test_prompt_size_rejected_before_network(self):
        with patch("frankenstein.core.urllib.request.urlopen") as call:
            with self.assertRaisesRegex(ValueError, "character limit"):
                self.adapter(max_prompt_chars=4).generate("", "12345")
        call.assert_not_called()

    def test_response_size_capped(self):
        with patch("frankenstein.core.urllib.request.urlopen",
                   return_value=FakeResponse(b"x" * 1025)):
            with self.assertRaisesRegex(RuntimeError, "byte limit"):
                self.adapter(max_response_bytes=1024).generate("", "prompt")

    def test_malformed_response_rejected(self):
        with patch("frankenstein.core.urllib.request.urlopen",
                   return_value=FakeResponse(b'{"choices":[]}')):
            with self.assertRaisesRegex(RuntimeError, "Unexpected"):
                self.adapter().generate("", "prompt")

    def test_health_check_is_get_and_sends_no_prompt(self):
        response = FakeResponse(b'{"data":[{"id":"qwen2.5:3b"}]}')
        with patch("frankenstein.core.urllib.request.urlopen", return_value=response) as call:
            self.assertTrue(self.adapter().health_check())
        request = call.call_args.args[0]
        self.assertEqual(request.method, "GET")
        self.assertTrue(request.full_url.endswith("/v1/models"))

    def test_health_check_fails_closed(self):
        with patch("frankenstein.core.urllib.request.urlopen", side_effect=OSError):
            self.assertFalse(self.adapter().health_check())


if __name__ == "__main__":
    unittest.main()
