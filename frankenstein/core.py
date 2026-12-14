"""Dependency-free orchestration core. Agreement between models is not proof."""

from __future__ import annotations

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


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevent endpoint redirects from escaping the configured trust boundary."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class OpenAICompatibleAdapter:
    """Adapter for local Ollama, LM Studio, vLLM, and compatible chat endpoints."""

    name: str
    base_url: str
    model: str
    api_key_env: str | None = None
    timeout_seconds: float = 120.0
    max_tokens: int = 1200
    temperature: float = 0.2

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.model.strip():
            raise ValueError("adapter name and model must not be empty")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if self.api_key_env is not None and not self.api_key_env.strip():
            raise ValueError("api_key_env must be a non-empty environment variable name")

    def _endpoint(self) -> str:
        parsed = urllib.parse.urlparse(self.base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("base_url must be an absolute HTTP(S) URL without credentials, query, or fragment")
        host = (parsed.hostname or "").lower()
        if parsed.scheme == "http" and host not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Plain HTTP is allowed only for loopback model servers")
        return self.base_url.rstrip("/") + "/chat/completions"

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
            raise TypeError("system_prompt and user_prompt must be strings")
        if not user_prompt.strip():
            raise ValueError("user_prompt must not be empty")

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if key:
                headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.build_opener(_NoRedirectHandler()).open(\n                request, timeout=self.timeout_seconds\n            ) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Model endpoint returned HTTP {exc.code} ({self.name})") from None
        except urllib.error.URLError as exc:
            reason = exc.reason
            reason_name = type(reason).__name__
            raise RuntimeError(f"Could not reach model endpoint ({self.name}): {reason_name}") from None
        except (TimeoutError, OSError):
            raise RuntimeError(f"Model endpoint transport failed ({self.name})") from None
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise RuntimeError(f"Model endpoint returned invalid JSON ({self.name})") from None

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(f"Unexpected model response ({self.name})") from None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"Model returned empty or non-text content ({self.name})")
        return ModelResponse(model=self.model, content=content, provider=self.name)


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

    def __init__(
        self,
        adapters: Mapping[str, ModelAdapter],
        primary_by_task: Mapping[str, str],
        reviewers: Sequence[str] = (),
    ) -> None:
        if not adapters:
            raise ValueError("At least one model adapter is required")
        self.adapters = dict(adapters)
        self.primary_by_task = dict(primary_by_task)
        self.reviewers = tuple(reviewers)
        for name in (*self.primary_by_task.values(), *self.reviewers):
            if name not in self.adapters:
                raise ValueError(f"Unknown adapter: {name}")

    def run(
        self,
        prompt: str,
        task_type: str = "general",
        system_prompt: str = (
            "Be careful. Separate verified facts, inferences, and unknowns. "
            "Never invent sources or claim tools you did not use."
        ),
        request_review: bool = True,
    ) -> RunResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        adapter_name = self.primary_by_task.get(
            task_type, self.primary_by_task.get("general")
        )
        if adapter_name is None:
            raise ValueError(f"No route for '{task_type}' and no general fallback")
        response = self.adapters[adapter_name].generate(system_prompt, prompt)
        result = RunResult(
            task_type=task_type,
            selected_model=f"{response.provider}:{response.model}",
            answer=response.content,
        )
        if not request_review or not self.reviewers:
            result.review_status = (
                "not_requested" if not request_review else "no_reviewers_configured"
            )
            return result

        review_prompt = (
            "Independently review the proposed answer. Identify factual errors, "
            "unsupported claims, missing caveats, and evidence checks. Do not "
            "assume it is correct because another model produced it.\n\n"
            f"Original task:\n{prompt}\n\nProposed answer:\n{response.content}"
        )
        for reviewer_name in self.reviewers:
            try:
                critique = self.adapters[reviewer_name].generate(
                    "Act as a skeptical, independent reviewer. Be specific and concise.",
                    review_prompt,
                )
                result.reviews.append(
                    ReviewResult(reviewer=reviewer_name, critique=critique.content)
                )
            except Exception as exc:
                result.reviews.append(
                    ReviewResult(reviewer=reviewer_name, error=f"review_failed:{type(exc).__name__}")
                )
        result.review_status = (
            "completed"
            if all(item.critique is not None for item in result.reviews)
            else "partial"
        )
        return result
