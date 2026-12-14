import json
import unittest
from unittest.mock import patch

from frankenstein.core import FrankensteinEngine, ModelResponse, OpenAICompatibleAdapter, _NoRedirectHandler


class FakeAdapter:
    def __init__(self, name, output):
        self.name = name
        self.output = output
        self.calls = []

    def generate(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return ModelResponse("fake-model", self.output, self.name)


class FakeHttpResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.body).encode("utf-8")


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


class OpenAICompatibleAdapterTests(unittest.TestCase):
    def adapter(self, **overrides):
        options = {
            "name": "ollama",
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "qwen2.5:3b",
        }
        options.update(overrides)
        return OpenAICompatibleAdapter(**options)

    def test_local_endpoint_and_response(self):
        payload = {"choices": [{"message": {"content": "local answer"}}]}
        with patch("urllib.request.build_opener") as build_opener:
            opener = build_opener.return_value
            opener.open.return_value = FakeHttpResponse(payload)
            result = self.adapter().generate("system", "hello")
        self.assertEqual(result.content, "local answer")
        self.assertEqual(result.provider, "ollama")
        self.assertEqual(opener.open.call_args.kwargs["timeout"], 120.0)
        request = opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/v1/chat/completions")
        sent = json.loads(request.data.decode("utf-8"))
        self.assertEqual(sent["model"], "qwen2.5:3b")

    def test_redirects_are_not_followed(self):
        handler = _NoRedirectHandler()
        request = __import__("urllib.request", fromlist=["Request"]).Request(
            "http://127.0.0.1:11434/v1/chat/completions"
        )
        self.assertIsNone(handler.redirect_request(request, None, 302, "Found", {}, "http://example.com/"))

    def test_remote_plain_http_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "loopback"):
            self.adapter(base_url="http://example.com/v1")._endpoint()

    def test_url_credentials_and_query_are_rejected(self):
        for url in ("http://user:pass@127.0.0.1:11434/v1",
                    "http://127.0.0.1:11434/v1?token=secret",
                    "http://127.0.0.1:11434/v1#fragment"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                self.adapter(base_url=url)._endpoint()

    def test_invalid_runtime_limits_are_rejected(self):
        for kwargs in ({"timeout_seconds": 0}, {"max_tokens": 0},
                       {"temperature": 2.1}, {"model": ""}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.adapter(**kwargs)

    def test_empty_prompt_is_rejected_before_network(self):
        with patch("urllib.request.build_opener") as call:
            with self.assertRaises(ValueError):
                self.adapter().generate("system", "  ")
        call.assert_not_called()

    def test_malformed_or_empty_response_is_rejected(self):
        for body in ({}, {"choices": []},
                     {"choices": [{"message": {"content": ""}}]},
                     {"choices": [{"message": {"content": [{"type": "text"}]}}]}):
            with self.subTest(body=body):
                with patch("urllib.request.build_opener") as build_opener:
                    build_opener.return_value.open.return_value = FakeHttpResponse(body)
                    with self.assertRaises(RuntimeError):
                        self.adapter().generate("system", "hello")


if __name__ == "__main__":
    unittest.main()
