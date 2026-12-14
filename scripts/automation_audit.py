#!/usr/bin/env python3
"""Fail-closed checks for dangerous GitHub Actions privilege combinations."""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def audit_workflow(source: str, name: str = "<workflow>") -> list[str]:
    """Return policy violations; intentionally conservative and dependency-free."""
    issues: list[str] = []
    lowered = source.lower()

    if re.search(r"(?m)^\s*permissions\s*:\s*write-all\s*$", source):
        issues.append(f"{name}: permissions: write-all is forbidden")

    if re.search(r"(?m)^\s*pull_request_target\s*:", source):
        if re.search(r"(?m)^\s*-\s*uses:\s*actions/checkout@", source):
            issues.append(f"{name}: pull_request_target must not checkout untrusted code")

    if re.search(r"(?m)^\s*workflow_run\s*:", source):
        if re.search(r"(?m)^\s*(contents|actions|packages|pull-requests):\s*write\s*$", source):
            issues.append(f"{name}: workflow_run must not receive write permissions")
        if re.search(r"(?m)^\s*(GITHUB_TOKEN|GH_TOKEN|[A-Z0-9_]*TOKEN)\s*:", source):
            issues.append(f"{name}: workflow_run must not expose token-like environment variables")
        if re.search(r"(?m)^\s*-\s*uses:\s*actions/checkout@[^\s]+", source):
            issues.append(f"{name}: workflow_run must not checkout a mutable/default ref")

    if re.search(r"(?m)^\s*permissions\s*:\s*{}\s*$", source):
        issues.append(f"{name}: empty permissions map is ambiguous; declare least privilege explicitly")

    return issues


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("workflows", nargs="+", type=Path)
    args = parser.parse_args()
    violations: list[str] = []
    for path in args.workflows:
        if not path.is_file():
            violations.append(f"{path}: workflow file not found")
            continue
        violations.extend(audit_workflow(path.read_text(encoding="utf-8"), str(path)))
    if violations:
        print("\n".join(f"FAIL: {item}" for item in violations))
        return 1
    print(f"PASS: {len(args.workflows)} workflow file(s) passed privilege-boundary checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
