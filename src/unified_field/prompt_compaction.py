"""Conservative, opt-in prompt compaction with caller-supplied token accounting.

No tokenizer dependency is bundled: measurements must use the target model's
actual tokenizer. The default policy preserves structure and fenced code.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


TokenCounter = Callable[[str], int]


@dataclass(frozen=True)
class CompressionMetrics:
    before_tokens: int
    after_tokens: int
    removed_lines: int

    @property
    def saved_tokens(self) -> int:
        return self.before_tokens - self.after_tokens

    @property
    def savings_percent(self) -> float:
        if self.before_tokens == 0:
            return 0.0
        return (self.saved_tokens / self.before_tokens) * 100.0


@dataclass(frozen=True)
class CompressionResult:
    text: str
    metrics: CompressionMetrics


def _is_structural(line: str) -> bool:
    stripped = line.lstrip()
    if not stripped:
        return True
    return (
        stripped.startswith(("#", "-", "*", ">", "`", "|"))
        or stripped[:1].isdigit()
    )


def compact_repeated_prose(
    prompt: str,
    token_counter: TokenCounter,
    *,
    enabled: bool = True,
) -> CompressionResult:
    """Remove exact duplicate prose lines outside fenced code blocks.

    First occurrence and original line order are retained. Markdown structure,
    blank lines, list items, headings, tables, and fenced code are untouched.
    Set enabled=False for a measurement-only pass.
    """
    if not callable(token_counter):
        raise TypeError("token_counter must be callable")
    before = token_counter(prompt)
    if isinstance(before, bool) or not isinstance(before, int) or before < 0:
        raise ValueError("token_counter must return a non-negative integer")

    if not enabled or not prompt:
        return CompressionResult(
            prompt, CompressionMetrics(before, before, 0)
        )

    output = []
    seen = set()
    in_fence = False
    removed = 0

    for line in prompt.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            output.append(line)
            continue
        if in_fence or _is_structural(line):
            output.append(line)
            continue

        key = line.rstrip("\r\n")
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        output.append(line)

    compacted = "".join(output)
    after = token_counter(compacted)
    if isinstance(after, bool) or not isinstance(after, int) or after < 0:
        raise ValueError("token_counter must return a non-negative integer")
    return CompressionResult(
        compacted, CompressionMetrics(before, after, removed)
    )
