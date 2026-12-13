"""CLI entry point for read-only PR governance audits."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

from client import GitHubAPIError, GitHubReadOnlyClient, collect_snapshot
from policy import evaluate_repository


def main(argv: Any = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed, read-only GitHub PR governance audit")
    parser.add_argument("--repo", help="owner/name; requires GitHub API access")
    parser.add_argument("--snapshot", type=Path, help="normalized JSON snapshot (offline mode)")
    parser.add_argument("--output", type=Path, help="write JSON report; stdout otherwise")
    parser.add_argument("--stale-days", type=int, default=30)
    args = parser.parse_args(argv)
    if bool(args.repo) == bool(args.snapshot):
        parser.error("provide exactly one of --repo or --snapshot")
    if args.stale_days < 1:
        parser.error("--stale-days must be >= 1")
    try:
        if args.snapshot:
            snapshot: Dict[str, Any] = json.loads(args.snapshot.read_text(encoding="utf-8"))
        else:
            if "/" not in args.repo:
                parser.error("--repo must be owner/name")
            owner, name = args.repo.split("/", 1)
            snapshot = collect_snapshot(owner, name, client=GitHubReadOnlyClient())
        report = evaluate_repository(snapshot, stale_days=args.stale_days)
        rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
        return 1 if report["repository_blocked"] or report["summary"]["blocked_prs"] else 0
    except (OSError, ValueError, GitHubAPIError) as exc:
        print(f"agent20: audit failed closed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
