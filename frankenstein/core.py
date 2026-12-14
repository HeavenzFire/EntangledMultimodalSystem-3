"""Dependency-free local inference adapter and orchestration core.

Loopback-only transport is the default. Model output is untrusted data.
"""
from __future__ import annotations

import ipaddress
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Mapping, Protocol, Sequence


@dataclass(frozen=True)
class ModelResponse:
    model: str
    content: str
    provider: str


class ModelAdapter(Protocol):
    name: str

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse: ...


@dataclass(frozen=True)
class OpenAICompatibleAdapter:
    """OpenAI-compatible adapter for Ollama, llama.cpp, LM Studio, etc.

    Remote HTTPS is an explicit opt-in. Prompts and completions are never logged.
    """
    name: str
    base_url: str
    model: str
    api_key_env: str | None = None
    timeout_seconds: float = 120.0
    max_tokens: int = 1200
    temperature: float = 0.2
    allow_remote_https: bool = False
    max_prompt_chars: int = 100_000
    max_response_bytes: int = 4 * 1024 * 1024

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip() or not self.model or not self.model.strip():
            raise ValueError("name and model must be non-empty")
        if not 0 < self.timeout_seconds <= 600:
            raise ValueError("timeout_seconds must be > 0 and <= 600")
        if not 1 <= self.max_tokens <= 32768:
            raise ValueError("max_tokens must be between 1 and 32768")
        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if not 1 <= self.max_prompt_chars <= 1_000_000:
            raise ValueError("max_prompt_chars must be between 1 and 1000000")
        if not 1024 <= self.max_response_bytes <= 32 * 1024 * 1024:
            raise ValueError("max_response_bytes must be between 1024 and 33554432")
        if self.api_key_env is not None and not self.api_key_env.strip():
            raise ValueError("api_key_env must be non-empty")

    def _validated_base(self) -> urllib.parse.ParseResult:
        parsed = urllib.parse.urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, query, or fragment")
        host = parsed.hostname.lower().rstrip(".")
        loopback = host == "localhost"
        try:
            loopback = loopback or ipaddress.ip_address(host).is_loopback
        except ValueError:
            pass
        if parsed.scheme == "http" and not loopback:
            raise ValueError("Plain HTTP is allowed only for loopback model servers")
        if parsed.scheme == "https" and not loopback and not self.allow_remote_https:
            raise ValueError("Remote HTTPS requires allow_remote_https=True")
        return parsed

    def _endpoint(self, suffix: str = "/chat/completions") -> str:
        self._validated_base()
        return self.base_url.rstrip("/") + suffix

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if key:
                headers["Authorization"] = "Bearer " + key
        return headers

    def _read_json(self, response: object) -> dict:
        raw = response.read(self.max_response_bytes + 1)
        if len(raw) > self.max_response_bytes:
            raise RuntimeError(f"Model response exceeded byte limit ({self.name})")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise RuntimeError(f"Model returned invalid JSON ({self.name})") from None
        if not isinstance(body, dict):
            raise RuntimeError(f"Unexpected model response ({self.name})")
        return body

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
            raise TypeError("prompts must be strings")
        if not user_prompt.strip():
            raise ValueError("user_prompt must not be empty")
        if len(system_prompt) + len(user_prompt) > self.max_prompt_chars:
            raise ValueError("combined prompts exceed configured character limit")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        request = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = self._read_json(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Model endpoint returned HTTP {exc.code} ({self.name})") from None
        except urllib.error.URLError:
            raise RuntimeError(f"Could not reach model endpoint ({self.name})") from None
        except TimeoutError:
            raise RuntimeError(f"Model request timed out ({self.name})") from None
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(f"Unexpected model response ({self.name})") from None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"Model returned empty content ({self.name})")
        return ModelResponse(self.model, content, self.name)

    def health_check(self) -> bool:
        """Probe /models without sending inference content; fail closed."""
        request = urllib.request.Request(
            self._endpoint("/models"), headers=self._headers(), method="GET"
        )
        try:
            with urllib.request.urlopen(request, timeout=min(self.timeout_seconds, 10.0)) as response:
                if not 200 <= response.status < 300:
                    return False
                body = self._read_json(response)
            return isinstance(body.get("data"), list)
        except (OSError, RuntimeError, TimeoutError):
            return False


@dataclass
class ReviewResult:
    reviewer: str
    critique: str | None = None
    error: str | None = None


@dataclass
class RunResult:
    task_type: str
    selected_model: str
    answer: str
    reviews: list[ReviewResult] = field(default_factory=list)
    review_status: str = "not_requested"

    def to_dict(self) -> dict:
        return asdict(self)


class FrankensteinEngine:
    """Routes tasks to a primary model and optionally collects independent reviews."""
    def __init__(self, adapters: Mapping[str, ModelAdapter],
                 primary_by_task: Mapping[str, str], reviewers: Sequence[str] = ()) -> None:
        if not adapters:
            raise ValueError("At least one model adapter is required")
        self.adapters = dict(adapters)
        self.primary_by_task = dict(primary_by_task)
        self.reviewers = tuple(reviewers)
        for name in (*self.primary_by_task.values(), *self.reviewers):
            if name not in self.adapters:
                raise ValueError(f"Unknown adapter: {name}")

    def run(self, prompt: str, task_type: str = "general",
            system_prompt: str = ("Be careful. Separate verified facts, inferences, and unknowns. "
                                  "Never invent sources or claim tools you did not use."),
            request_review: bool = True) -> RunResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        adapter_name = self.primary_by_task.get(task_type, self.primary_by_task.get("general"))
        if adapter_name is None:
            raise ValueError(f"No route for '{task_type}' and no general fallback")
        response = self.adapters[adapter_name].generate(system_prompt, prompt)
        result = RunResult(task_type, f"{response.provider}:{response.model}", response.content)
        if not request_review or not self.reviewers:
            result.review_status = "not_requested" if not request_review else "no_reviewers_configured"
            return result
        review_prompt = (
            "Independently review the proposed answer. Identify factual errors, unsupported claims, "
            "missing caveats, and evidence checks. Do not assume it is correct because another model "
            "produced it.\n\nOriginal task:\n" + prompt + "\n\nProposed answer:\n" + response.content
        )
        for reviewer_name in self.reviewers:
            try:
                critique = self.adapters[reviewer_name].generate(
                    "Act as a skeptical, independent reviewer. Be specific and concise.", review_prompt
                )
                result.reviews.append(ReviewResult(reviewer_name, critique=critique.content))
            except Exception as exc:
                result.reviews.append(ReviewResult(
                    reviewer_name, error=f"review_failed:{type(exc).__name__}"
                ))
        result.review_status = ("completed" if all(x.critique is not None for x in result.reviews)
                                else "partial")
        return result
