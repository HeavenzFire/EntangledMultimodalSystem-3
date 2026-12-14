"""Offline unit tests for UF-04; all HTTP is mocked."""
import json
import unittest
from unittest.mock import patch

from frankenstein.ollama_node import (
    HybridModelNode, LocalOllamaNode, NodeConfig, OllamaNodeError,
)


class FakeResponse:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


class OllamaNodeTests(unittest.TestCase):
    def test_http_non_loopback_is_rejected(self):
        with self.assertRaises(ValueError):
            NodeConfig(base_url="http://example.com:11434")

    def test_https_remote_endpoint_is_valid(self):
        self.assertEqual(NodeConfig(base_url="https://ollama.example").base_url,
                         "https://ollama.example")

    def test_health_reports_model_inventory(self):
        node = LocalOllamaNode()
        with patch("urllib.request.urlopen", side_effect=[
            FakeResponse({"version": "0.5.0"}),
            FakeResponse({"models": [{"name": "qwen2.5:3b"}]}),
        ]):
            result = node.health()
        self.assertTrue(result["ok"])
        self.assertTrue(result["model_available"])

    def test_generate_uses_native_chat_and_emits_v1_metadata_only(self):
        events = []
        node = LocalOllamaNode(event_sink=events.append)
        with patch("urllib.request.urlopen", return_value=FakeResponse({
            "model": "qwen2.5:3b", "message": {"content": "hello"}, "done": True
        })) as call:
            result = node.generate("private prompt")
        request = call.call_args.args[0]
        payload = json.loads(request.data)
        self.assertTrue(request.full_url.endswith("/api/chat"))
        self.assertFalse(payload["stream"])
        self.assertEqual(result["content"], "hello")
        self.assertEqual(events[0]["type"], "heavenzfire.event.v1")
        self.assertNotIn("private prompt", json.dumps(events[0]))

    def test_invalid_or_empty_prompt_rejected(self):
        with self.assertRaises(ValueError):
            LocalOllamaNode().generate(" ")

    def test_hybrid_does_not_fallback_without_both_opt_ins(self):
        remote_calls = []
        local = LocalOllamaNode()
        hybrid = HybridModelNode(local, lambda system, prompt: remote_calls.append(prompt) or "remote")
        with patch.object(local, "generate", side_effect=OllamaNodeError("offline")):
            with self.assertRaises(OllamaNodeError):
                hybrid.generate("sensitive")
        self.assertEqual(remote_calls, [])

    def test_hybrid_fallback_requires_both_opt_ins(self):
        local = LocalOllamaNode()
        hybrid = HybridModelNode(local, lambda system, prompt: "remote answer")
        with patch.object(local, "generate", side_effect=OllamaNodeError("offline")):
            result = hybrid.generate(
                "approved", allow_remote_fallback=True, remote_data_approved=True
            )
        self.assertEqual(result["route"], "remote_fallback")

    def test_remote_failure_is_not_silently_masked(self):
        local = LocalOllamaNode()
        hybrid = HybridModelNode(local, lambda system, prompt: "")
        with patch.object(local, "generate", side_effect=OllamaNodeError("offline")):
            with self.assertRaises(OllamaNodeError):
                hybrid.generate("approved", allow_remote_fallback=True,
                                remote_data_approved=True)


if __name__ == "__main__":
    unittest.main()
