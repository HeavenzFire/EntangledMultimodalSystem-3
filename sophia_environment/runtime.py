"""Sophia's independent local runtime. No cloud, Muse, or platform dependency.

This package defines 16 worker slots; it does not claim they are running until
an operator starts work through the local runtime.
"""
from __future__ import annotations

SOPHIA_OWNER = "Zachary Dakota Hulse"

import argparse
import copy
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping


class Gate(IntEnum):
    DENY = -1
    ABSTAIN = 0
    ALLOW = 1


@dataclass(frozen=True)
class Vote:
    reviewer_id: str
    decision: Gate
    evidence: str = ""


@dataclass(frozen=True)
class Consensus:
    decision: Gate
    allow: int
    deny: int
    abstain: int
    reviewers: tuple[str, ...]


@dataclass(frozen=True)
class ConsensusPolicy:
    minimum_reviewers: int = 3
    minimum_allow: int = 2
    deny_veto: bool = True

    def resolve(self, votes: Iterable[Vote]) -> Consensus:
        ordered = sorted(votes, key=lambda vote: vote.reviewer_id)
        ids = [vote.reviewer_id for vote in ordered]
        if len(ids) != len(set(ids)):
            raise ValueError("reviewer_id values must be unique")
        allow = sum(v.decision == Gate.ALLOW for v in ordered)
        deny = sum(v.decision == Gate.DENY for v in ordered)
        abstain = sum(v.decision == Gate.ABSTAIN for v in ordered)
        if len(ordered) < self.minimum_reviewers:
            decision = Gate.ABSTAIN
        elif self.deny_veto and deny:
            decision = Gate.DENY
        elif allow >= self.minimum_allow and not deny:
            decision = Gate.ALLOW
        else:
            decision = Gate.ABSTAIN
        return Consensus(decision, allow, deny, abstain, tuple(ids))


@dataclass(frozen=True)
class WorkerSpec:
    worker_id: str
    specialty: str
    description: str


WORKER_SPECS: tuple[WorkerSpec, ...] = (
    WorkerSpec("mini-01", "intake", "Normalize requests and acceptance criteria."),
    WorkerSpec("mini-02", "planner", "Break work into bounded, reviewable steps."),
    WorkerSpec("mini-03", "research", "Gather operator-supplied evidence."),
    WorkerSpec("mini-04", "architecture", "Check boundaries and interfaces."),
    WorkerSpec("mini-05", "implementation", "Prepare isolated implementation changes."),
    WorkerSpec("mini-06", "test", "Run declared tests and report results."),
    WorkerSpec("mini-07", "security", "Check permissions, paths, and data handling."),
    WorkerSpec("mini-08", "privacy", "Check local-only and retention requirements."),
    WorkerSpec("mini-09", "provenance", "Record source, hashes, and change lineage."),
    WorkerSpec("mini-10", "performance", "Measure latency and resource use."),
    WorkerSpec("mini-11", "reliability", "Exercise retries and failure recovery."),
    WorkerSpec("mini-12", "documentation", "Maintain operator-facing documentation."),
    WorkerSpec("mini-13", "integration", "Check sibling interfaces and compatibility."),
    WorkerSpec("mini-14", "review-a", "Independent acceptance review A."),
    WorkerSpec("mini-15", "review-b", "Independent acceptance review B."),
    WorkerSpec("mini-16", "release", "Verify release gates; never self-approve."),
)


@dataclass
class JobRecord:
    job_id: str
    status: str
    attempts: int
    output: Any = None
    reason: str = ""
    consensus: dict[str, Any] | None = None
    events: list[str] = field(default_factory=list)


class Workspace:
    """Explicitly provisioned local workspace, separate from platform previews."""

    DIRECTORIES = ("room", "projects", "inbox", "outbox", "memory", "logs", "agents")

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()

    @classmethod
    def default_root(cls) -> Path:
        override = os.environ.get("SOPHIA_HOME")
        if override:
            return Path(override).expanduser()
        local = os.environ.get("LOCALAPPDATA")
        if local:
            return Path(local) / "HeavenzFire" / "Sophia"
        return Path.home() / ".local" / "share" / "heavenzfire" / "sophia"

    def provision(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        for name in self.DIRECTORIES:
            (self.root / name).mkdir(exist_ok=True)
        marker = self.root / "WORKSPACE.json"
        if not marker.exists():
            self.write_json("WORKSPACE.json", {
                "owner": "Zachary Dakota Hulse",
                "environment": "Sophia local workspace",
                "mode": "local-first",
                "platform_preview_is_separate": True,
                "created_by": "sophia_environment.Workspace.provision",
            })
        return self.root

    def resolve(self, relative: str | Path) -> Path:
        candidate = (self.root / relative).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValueError("workspace path escapes the Sophia root")
        return candidate

    def write_text(self, relative: str | Path, content: str) -> Path:
        target = self.resolve(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=".sophia-", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, target)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise
        return target

    def write_json(self, relative: str | Path, value: Mapping[str, Any]) -> Path:
        return self.write_text(relative, json.dumps(value, indent=2, sort_keys=True) + "\n")

    def status(self) -> dict[str, Any]:
        return {
            "owner": "Zachary Dakota Hulse",
            "root": str(self.root),
            "provisioned": self.root.exists(),
            "directories": {
                name: (self.root / name).is_dir() for name in self.DIRECTORIES
            },
            "worker_slots_defined": len(WORKER_SPECS),
            "workers_running": 0,
            "platform_preview_connected": False,
        }


Handler = Callable[[dict[str, Any]], Any]
TestGate = Callable[[Any], bool]
Verifier = Callable[[Any], Iterable[Vote]]


class AgentOrchestrator:
    """Bounded, replayable task runner with fail-closed ternary review."""

    def __init__(
        self,
        handlers: Mapping[str, Handler] | None = None,
        policy: ConsensusPolicy | None = None,
        max_attempts: int = 2,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least one")
        self.handlers = dict(handlers or {})
        self.policy = policy or ConsensusPolicy()
        self.max_attempts = max_attempts
        self.records: list[JobRecord] = []

    def run(
        self,
        job_id: str,
        handler_name: str,
        payload: Mapping[str, Any],
        test_gate: TestGate,
        verifier: Verifier,
    ) -> JobRecord:
        if handler_name not in self.handlers:
            raise KeyError(f"no registered handler: {handler_name}")
        record = JobRecord(job_id=job_id, status="running", attempts=0)
        self.records.append(record)
        handler = self.handlers[handler_name]
        for attempt in range(1, self.max_attempts + 1):
            record.attempts = attempt
            record.events.append(f"attempt:{attempt}:input-copied")
            try:
                candidate = handler(copy.deepcopy(dict(payload)))
                record.events.append(f"attempt:{attempt}:handler-complete")
                if not test_gate(candidate):
                    record.events.append(f"attempt:{attempt}:quality-gate-failed")
                    record.reason = "quality gate rejected candidate"
                    continue
                record.events.append(f"attempt:{attempt}:quality-gate-passed")
                consensus = self.policy.resolve(verifier(candidate))
                record.consensus = {
                    "decision": consensus.decision.name,
                    "allow": consensus.allow,
                    "deny": consensus.deny,
                    "abstain": consensus.abstain,
                    "reviewers": list(consensus.reviewers),
                }
                if consensus.decision == Gate.ALLOW:
                    record.status = "accepted"
                    record.output = candidate
                    record.events.append(f"attempt:{attempt}:consensus-allow")
                    return record
                record.reason = f"consensus {consensus.decision.name}"
                record.events.append(f"attempt:{attempt}:consensus-{consensus.decision.name.lower()}")
            except Exception as exc:  # job failure is recorded, not hidden
                record.reason = f"{type(exc).__name__}: {exc}"
                record.events.append(f"attempt:{attempt}:handler-error")
        record.status = "rejected"
        record.events.append("job:rejected-after-bounded-retries")
        return record


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Sophia local workspace")
    parser.add_argument("command", choices=("init", "status", "room"))
    parser.add_argument("--root", default=str(Workspace.default_root()))
    args = parser.parse_args()
    workspace = Workspace(args.root)
    if args.command == "init":
        print(f"Sophia workspace provisioned: {workspace.provision()}")
    elif args.command == "status":
        print(json.dumps(workspace.status(), indent=2))
    else:
        workspace.provision()
        print(f"Sophia room: {workspace.resolve('room')}")
        print("Open this directory in your local editor or file manager.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
