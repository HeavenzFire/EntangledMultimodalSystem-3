"""Local Ollama node with explicit, consent-gated hybrid fallback.

The node never sends prompts to a remote provider unless BOTH
allow_remote_fallback and remote_data_approved are true.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping


class OllamaNodeError(RuntimeError):
    """A sanitized local-node failure."""


@dataclass(frozen=True)
class NodeConfig:
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:3b"
    timeout_seconds: float = 30.0
    keep_alive: str = "5m"
    temperature: float = 0.2
    num_predict: int = 1024

    def __post_init__(self) -> None:
        parsed = urllib.parse.urlsplit(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, query, or fragment")
        host = parsed.hostname.lower()
        if parsed.scheme == "http" and host not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Plain HTTP is allowed only for loopback Ollama")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if self.timeout_seconds <= 0 or self.num_predict <= 0:
            raise ValueError("timeout_seconds and num_predict must be positive")


class LocalOllamaNode:
    """Ollama-native /api endpoints; no third-party dependencies or telemetry."""

    def __init__(
        self,
        config: NodeConfig = NodeConfig(),
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.event_sink = event_sink

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = self.config.base_url.rstrip("/") + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url, data=data,
            headers={"Accept": "application/json", **(
                {"Content-Type": "application/json"} if data is not None else {}
            )},
            method="GET" if data is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise OllamaNodeError(f"Ollama returned HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = "timeout" if isinstance(exc, TimeoutError) else "unreachable"
            raise OllamaNodeError(f"Ollama is {reason}") from None
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise OllamaNodeError("Ollama returned invalid JSON") from None
        if not isinstance(decoded, dict):
            raise OllamaNodeError("Ollama returned an unexpected response")
        return decoded

    def health(self) -> dict[str, Any]:
        """Return readiness and locally installed model names."""
        try:
            version = self._request("/api/version")
            tags = self._request("/api/tags")
            models = tags.get("models", [])
            if not isinstance(models, list):
                raise OllamaNodeError("Ollama model list is malformed")
            names = [
                item.get("name") for item in models
                if isinstance(item, dict) and isinstance(item.get("name"), str)
            ]
            return {
                "ok": True, "provider": "ollama", "version": version.get("version"),
                "configured_model": self.config.model,
                "model_available": self.config.model in names,
                "models": names,
            }
        except OllamaNodeError as exc:
            return {
                "ok": False, "provider": "ollama", "configured_model": self.config.model,
                "error": str(exc),
            }

    def generate(self, prompt: str, system_prompt: str = "") -> dict[str, Any]:
        """Run a non-streaming local chat completion and emit a metadata-only event."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        body = self._request("/api/chat", {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.config.keep_alive,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.num_predict,
            },
        })
        message = body.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise OllamaNodeError("Ollama response contained no message content")
        result = {
            "provider": "ollama", "model": body.get("model", self.config.model),
            "content": content, "done": body.get("done", True),
            "route": "local",
        }
        self._emit("model.completed", {"provider": "ollama", "model": result["model"], "route": "local"})
        return result

    def _emit(self, event_name: str, data: Mapping[str, Any]) -> None:
        if self.event_sink is None:
            return
        event = {
            "type": "heavenzfire.event.v1",
            "event_id": str(uuid.uuid4()),
            "occurred_at": datetime.now(timezone.utc).isoformat(),
            "source": "uf-04-local-ollama-node",
            "event": event_name,
            "data": dict(data),
        }
        try:
            self.event_sink(event)
        except Exception:
            # Event transport failure must not discard a successful local inference.
            pass


class HybridModelNode:
    """Local-first routing; remote fallback requires two independent opt-ins."""

    def __init__(
        self,
        local: LocalOllamaNode,
        remote_generate: Callable[[str, str], str] | None = None,
    ) -> None:
        self.local = local
        self.remote_generate = remote_generate

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        *,
        allow_remote_fallback: bool = False,
        remote_data_approved: bool = False,
    ) -> dict[str, Any]:
        try:
            return self.local.generate(prompt, system_prompt)
        except (OllamaNodeError, OSError) as local_error:
            if not (allow_remote_fallback and remote_data_approved and self.remote_generate):
                raise OllamaNodeError(
                    "Local Ollama unavailable; remote fallback was not authorized"
                ) from None
            content = self.remote_generate(system_prompt, prompt)
            if not isinstance(content, str) or not content.strip():
                raise OllamaNodeError("Remote fallback returned empty content")
            return {
                "provider": "remote", "model": "configured-remote",
                "content": content, "done": True, "route": "remote_fallback",
                "local_error": str(local_error),
            }
