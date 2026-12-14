import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from frankenstein.ollama_node import (
    ModelNotInstalled,
    OllamaNode,
    OllamaNodeConfig,
    OllamaProtocolError,
)


class FakeOllamaHandler(BaseHTTPRequestHandler):
    calls = []
    mode = "ok"

    def log_message(self, *_args):
        pass

    def _send(self, payload, status=200):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        type(self).calls.append(("GET", self.path, None))
        if self.path == "/api/version" and type(self).mode == "redirect":
            self.send_response(302)
            self.send_header("Location", "http://203.0.113.9:11434/api/version")
            self.end_headers()
        elif self.path == "/api/version":
            self._send({"version": "0.6.0"})
        elif self.path == "/api/tags":
            self._send({"models": [
                {"name": "qwen2.5:3b", "size": 1234},
                {"name": "gemma3:1b", "size": 567},
            ]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        type(self).calls.append(("POST", self.path, payload))
        if self.path == "/api/chat":
            if type(self).mode == "malformed":
                self._send({"message": {}})
            else:
                self._send({
                    "model": payload["model"],
                    "message": {"role": "assistant", "content": "local response"},
                    "done": True,
                    "eval_count": 9,
                })
        else:
            self._send({"error": "not found"}, 404)


class OllamaNodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        FakeOllamaHandler.calls = []
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        FakeOllamaHandler.calls = []
        FakeOllamaHandler.mode = "ok"
        self.node = OllamaNode(OllamaNodeConfig(
            base_url=self.base_url, timeout_seconds=1, request_timeout_seconds=1
        ))

    def test_rejects_non_loopback_http(self):
        with self.assertRaises(ValueError):
            OllamaNodeConfig(base_url="http://192.0.2.10:11434")

    def test_rejects_https_and_missing_port(self):
        with self.assertRaises(ValueError):
            OllamaNodeConfig(base_url="https://127.0.0.1:11434")
        with self.assertRaises(ValueError):
            OllamaNodeConfig(base_url="http://localhost:11434")
        with self.assertRaises(ValueError):
            OllamaNodeConfig(base_url="http://localhost")

    def test_health_checks_version_and_model_inventory(self):
        health = self.node.health()
        self.assertTrue(health.ok)
        self.assertEqual(health.version, "0.6.0")
        self.assertEqual([m.name for m in health.models], ["gemma3:1b", "qwen2.5:3b"])
        self.assertIsNotNone(health.latency_ms)

    def test_chat_uses_native_api_and_explicit_model(self):
        reply = self.node.chat("qwen2.5:3b", "Say hello", system="Be concise")
        self.assertEqual(reply.response, "local response")
        self.assertTrue(reply.done)
        self.assertEqual(reply.eval_count, 9)
        call = [c for c in FakeOllamaHandler.calls if c[0] == "POST"][0]
        self.assertEqual(call[1], "/api/chat")
        self.assertFalse(call[2]["stream"])
        self.assertEqual(call[2]["model"], "qwen2.5:3b")
        self.assertEqual(call[2]["messages"][0]["role"], "system")

    def test_missing_model_fails_before_chat_request(self):
        with self.assertRaises(ModelNotInstalled):
            self.node.chat("not-installed:latest", "hello")
        self.assertFalse(any(c[0] == "POST" for c in FakeOllamaHandler.calls))

    def test_rejects_empty_prompt_and_invalid_generation_options(self):
        with self.assertRaises(ValueError):
            self.node.chat("qwen2.5:3b", " ")
        with self.assertRaises(ValueError):
            self.node.chat("qwen2.5:3b", "hello", temperature=3)
        with self.assertRaises(ValueError):
            self.node.chat("qwen2.5:3b", "hello", num_predict=0)

    def test_malformed_chat_payload_is_rejected(self):
        FakeOllamaHandler.mode = "malformed"
        with self.assertRaises(OllamaProtocolError):
            self.node.chat("qwen2.5:3b", "hello")

    def test_local_service_redirect_is_not_followed(self):
        FakeOllamaHandler.mode = "redirect"
        health = self.node.health()
        self.assertFalse(health.ok)
        self.assertIn("Local Ollama request failed", health.error)

    def test_base_url_cannot_embed_credentials_or_paths(self):
        with self.assertRaises(ValueError):
            OllamaNodeConfig(base_url="http://user:pass@127.0.0.1:11434")
        with self.assertRaises(ValueError):
            OllamaNodeConfig(base_url="http://127.0.0.1:11434/proxy")

    def test_response_size_limit_is_enforced_by_config(self):
        with self.assertRaises(ValueError):
            OllamaNodeConfig(base_url=self.base_url, max_response_bytes=10)


if __name__ == "__main__":
    unittest.main()
