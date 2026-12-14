"""Hardened, dependency-free client for a local Ollama node.

The client never starts Ollama, downloads models, follows redirects, or sends
data to non-loopback hosts. Callers must choose an installed model explicitly.
"""
from __future__ import annotations

import ipaddress
import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any


class OllamaNodeError(RuntimeError):
    """Base exception for local Ollama node failures."""


class OllamaUnavailable(OllamaNodeError):
    """The configured local Ollama API could not be reached."""


class ModelNotInstalled(OllamaNodeError):
    """The requested model is not present in the local Ollama inventory."""


class OllamaProtocolError(OllamaNodeError):
    """Ollama returned an invalid or unexpected response."""


def _is_loopback(host: str) -> bool:
    # Require an IP literal. Even localhost can be overridden in a hosts file.
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevent a local service from redirecting prompts to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class OllamaNodeConfig:
    base_url: str = "http://127.0.0.1:11434"
    timeout_seconds: float = 5.0
    request_timeout_seconds: float = 90.0
    max_response_bytes: int = 4 * 1024 * 1024

    def __post_init__(self) -> None:
        parsed = urllib.parse.urlparse(self.base_url)
        try:
            port = parsed.port
        except ValueError:
            port = None
        if parsed.scheme != "http" or not parsed.hostname or not port:
            raise ValueError("Ollama base_url must be http://<loopback-IP>:<port>")
        if not _is_loopback(parsed.hostname):
            raise ValueError("Ollama is local-only: base_url host must be a loopback IP literal")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Ollama base_url must not contain credentials, query, or fragment")
        if parsed.path not in ("", "/"):
            raise ValueError("Ollama base_url must be an origin without a path")
        if self.timeout_seconds <= 0 or self.request_timeout_seconds <= 0:
            raise ValueError("timeouts must be positive")
        if self.max_response_bytes < 1024:
            raise ValueError("max_response_bytes must be at least 1024")


@dataclass(frozen=True)
class OllamaModel:
    name: str
    size_bytes: int | None = None
    modified_at: str | None = None


@dataclass(frozen=True)
class OllamaHealth:
    ok: bool
    base_url: str
    version: str | None
    models: tuple[OllamaModel, ...]
    latency_ms: float | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OllamaReply:
    model: str
    response: str
    done: bool
    total_duration_ns: int | None = None
    prompt_eval_count: int | None = None
    eval_count: int | None = None


class OllamaNode:
    """Small local-only Ollama API client with explicit model selection."""

    def __init__(self, config: OllamaNodeConfig | None = None) -> None:
        self.config = config or OllamaNodeConfig()
        self._origin = self.config.base_url.rstrip("/")
        self._http = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if path not in ("/api/version", "/api/tags", "/api/chat"):
            raise ValueError("Unsupported Ollama API path")
        url = self._origin + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            method="GET" if payload is None else "POST",
        )
        timeout = self.config.timeout_seconds if payload is None else self.config.request_timeout_seconds
        try:
            with self._http.open(request, timeout=timeout) as response:
                raw = response.read(self.config.max_response_bytes + 1)
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            reason = getattr(exc, "reason", None) or type(exc).__name__
            raise OllamaUnavailable(f"Local Ollama request failed: {reason}") from None
        if len(raw) > self.config.max_response_bytes:
            raise OllamaProtocolError("Ollama response exceeded configured size limit")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise OllamaProtocolError("Ollama returned invalid JSON") from None
        if not isinstance(body, dict):
            raise OllamaProtocolError("Ollama response must be a JSON object")
        return body

    def version(self) -> str:
        body = self._request("/api/version")
        version = body.get("version")
        if not isinstance(version, str) or not version.strip():
            raise OllamaProtocolError("Ollama version response is missing a version string")
        return version

    def list_models(self) -> tuple[OllamaModel, ...]:
        body = self._request("/api/tags")
        entries = body.get("models")
        if not isinstance(entries, list):
            raise OllamaProtocolError("Ollama model inventory is missing its models array")
        models: list[OllamaModel] = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                raise OllamaProtocolError("Ollama model inventory contains an invalid entry")
            size = entry.get("size")
            models.append(OllamaModel(
                name=entry["name"],
                size_bytes=size if isinstance(size, int) and size >= 0 else None,
                modified_at=entry.get("modified_at") if isinstance(entry.get("modified_at"), str) else None,
            ))
        return tuple(sorted(models, key=lambda item: item.name))

    def health(self) -> OllamaHealth:
        started = time.monotonic()
        try:
            version = self.version()
            models = self.list_models()
            return OllamaHealth(
                ok=True, base_url=self._origin, version=version, models=models,
                latency_ms=round((time.monotonic() - started) * 1000, 2),
            )
        except OllamaNodeError as exc:
            return OllamaHealth(
                ok=False, base_url=self._origin, version=None, models=(),
                latency_ms=round((time.monotonic() - started) * 1000, 2),
                error=str(exc),
            )

    def chat(
        self,
        model: str,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.2,
        num_predict: int = 512,
    ) -> OllamaReply:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty explicit model name")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if not 1 <= num_predict <= 8192:
            raise ValueError("num_predict must be between 1 and 8192")

        installed = {entry.name for entry in self.list_models()}
        if model not in installed:
            raise ModelNotInstalled(f"Model is not installed locally: {model}")

        messages = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body = self._request("/api/chat", {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": num_predict},
        })
        message = body.get("message")
        response = message.get("content") if isinstance(message, dict) else None
        if not isinstance(response, str) or not response.strip():
            raise OllamaProtocolError("Ollama chat response is missing message.content")
        returned_model = body.get("model")
        return OllamaReply(
            model=returned_model if isinstance(returned_model, str) else model,
            response=response,
            done=body.get("done") is True,
            total_duration_ns=body.get("total_duration") if isinstance(body.get("total_duration"), int) else None,
            prompt_eval_count=body.get("prompt_eval_count") if isinstance(body.get("prompt_eval_count"), int) else None,
            eval_count=body.get("eval_count") if isinstance(body.get("eval_count"), int) else None,
        )
