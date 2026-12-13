"""Pure policy engine: no network, mutation, credentials, or merge capability."""
from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str
    message: str
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "severity": self.severity,
                "message": self.message, "evidence": dict(self.evidence)}


@dataclass
class PullRequestAssessment:
    number: int
    title: str
    head_sha: str
    base_branch: str
    state: str
    findings: List[Finding] = field(default_factory=list)
    required_checks: List[str] = field(default_factory=list)
    passed_checks: List[str] = field(default_factory=list)
    blocked: bool = True

    def as_dict(self) -> Dict[str, Any]:
        return {"number": self.number, "title": self.title,
                "head_sha": self.head_sha, "base_branch": self.base_branch,
                "state": self.state, "blocked": self.blocked,
                "required_checks": self.required_checks,
                "passed_checks": self.passed_checks,
                "findings": [f.as_dict() for f in self.findings]}


def _dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def _check_map(pr: Mapping[str, Any]) -> Dict[str, str]:
    """Resolve repeated check-run names by newest start time; ties fail closed."""
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for check in pr.get("check_runs", []) or []:
        name = str(check.get("name", "")).strip()
        if name:
            grouped.setdefault(name, []).append(check)
    result: Dict[str, str] = {}
    for name, runs in grouped.items():
        def stamp(run: Mapping[str, Any]) -> str:
            return str(run.get("started_at") or run.get("completed_at") or "")
        dated = [run for run in runs if stamp(run)]
        if dated:
            newest_stamp = max(stamp(run) for run in dated)
            newest = [run for run in dated if stamp(run) == newest_stamp]
        else:
            newest = runs
        states = [str(run.get("conclusion") or run.get("status") or "unknown").lower()
                  for run in newest]
        result[name] = states[0] if len(set(states)) == 1 else "ambiguous"
    for status in pr.get("statuses", []) or []:
        name = str(status.get("context", "")).strip()
        state = str(status.get("state", "unknown")).lower()
        if name and (name not in result or state in {"failure", "error"}):
            result[name] = state
    return result

def _ruleset_applies(ruleset: Mapping[str, Any], branch: str) -> Optional[bool]:
    conditions = ruleset.get("conditions") or {}
    ref_name = conditions.get("ref_name") or {}
    includes, excludes = ref_name.get("include") or [], ref_name.get("exclude") or []
    if not includes:
        return None
    ref = "refs/heads/" + branch
    return any(p == "~DEFAULT_BRANCH" or fnmatch(ref, str(p)) for p in includes) and not any(
        fnmatch(ref, str(p)) for p in excludes)


def _required_checks(protection: Mapping[str, Any], rulesets: Sequence[Mapping[str, Any]]) -> Tuple[Set[str], bool]:
    required: Set[str] = set()
    configured = False
    checks = protection.get("required_status_checks") or {}
    for item in checks.get("checks", []) or []:
        if item.get("context"):
            required.add(str(item["context"]))
            configured = True
    for context in checks.get("contexts", []) or []:
        required.add(str(context))
        configured = True
    for ruleset in rulesets:
        if str(ruleset.get("enforcement", "active")).lower() != "active":
            continue
        for rule in ruleset.get("rules", []) or []:
            if rule.get("type") == "required_status_checks":
                for item in (rule.get("parameters") or {}).get("required_status_checks", []) or []:
                    if item.get("context"):
                        required.add(str(item["context"]))
                        configured = True
    return required, configured


def _required_approvals(protection: Mapping[str, Any], rulesets: Sequence[Mapping[str, Any]]) -> Optional[int]:
    count = (protection.get("required_pull_request_reviews") or {}).get("required_approving_review_count")
    if count is not None:
        try:
            return max(0, int(count))
        except (TypeError, ValueError):
            return None
    for ruleset in rulesets:
        if str(ruleset.get("enforcement", "active")).lower() == "active":
            for rule in ruleset.get("rules", []) or []:
                if rule.get("type") == "pull_request":
                    value = (rule.get("parameters") or {}).get("required_approving_review_count")
                    if value is not None:
                        try:
                            return max(0, int(value))
                        except (TypeError, ValueError):
                            return None
    return None


def _latest_reviews(reviews: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    latest: Dict[str, Tuple[str, Mapping[str, Any]]] = {}
    for review in reviews:
        user, author = review.get("user") or {}, review.get("author") or {}
        login = str(user.get("login") or author.get("login") or "")
        if not login:
            continue
        submitted = str(review.get("submitted_at") or "")
        if login not in latest or submitted >= latest[login][0]:
            latest[login] = (submitted, review)
    return {login: review for login, (_, review) in latest.items()
            if str(review.get("state") or "PENDING").upper() != "DISMISSED"}


def _dependency_graph(prs: Sequence[Mapping[str, Any]]) -> Tuple[Dict[int, Set[int]], List[Finding]]:
    import re
    graph: Dict[int, Set[int]] = {}
    numbers = {int(p["number"]) for p in prs if p.get("number") is not None}
    findings: List[Finding] = []
    pattern = re.compile(r"(?:depends\s+on|stacked\s+on|requires)\s+#(\d+)", re.I)
    head_to_number = {str((p.get("head") or {}).get("ref") or ""): int(p["number"])
                      for p in prs if p.get("number") is not None}
    for pr in prs:
        n = int(pr["number"])
        deps = {int(x) for x in pattern.findall(str(pr.get("body") or ""))}
        base_ref = str((pr.get("base") or {}).get("ref") or "")
        if base_ref in head_to_number and head_to_number[base_ref] != n:
            deps.add(head_to_number[base_ref])
        graph[n] = deps
        for dep in sorted(deps - numbers):
            findings.append(Finding("DEPENDENCY_NOT_OPEN", "warning",
                f"PR #{n} references dependency #{dep}, which is not in the open-PR snapshot.",
                {"pr": n, "dependency": dep}))
    visiting: List[int] = []
    visited: Set[int] = set()
    cycles: Set[Tuple[int, ...]] = set()

    def visit(node: int) -> None:
        if node in visiting:
            cycles.add(tuple(visiting[visiting.index(node):] + [node]))
            return
        if node in visited:
            return
        visiting.append(node)
        for dep in graph.get(node, set()):
            if dep in graph:
                visit(dep)
        visiting.pop()
        visited.add(node)

    for node in graph:
        visit(node)
    for cycle in sorted(cycles):
        findings.append(Finding("DEPENDENCY_CYCLE", "error",
            "PR stack dependency cycle detected.", {"cycle": list(cycle)}))
    return graph, findings


def evaluate_repository(snapshot: Mapping[str, Any], *, now: Optional[datetime] = None,
                        stale_days: int = 30) -> Dict[str, Any]:
    if stale_days < 1:
        raise ValueError("stale_days must be >= 1")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    prs = list(snapshot.get("pull_requests") or [])
    protection, rulesets = snapshot.get("protection") or {}, list(snapshot.get("rulesets") or [])
    repo_findings: List[Finding] = []
    if not snapshot.get("protection_readable", True):
        repo_findings.append(Finding("PROTECTION_UNVERIFIED", "error",
            "Branch protection could not be read; repository protection is unverified."))
    default_branch = str(snapshot.get("default_branch") or "main")
    active = [r for r in rulesets if str(r.get("enforcement", "")).lower() == "active"]
    applicable = [r for r in active if _ruleset_applies(r, default_branch) is True]
    unknown = [r for r in active if _ruleset_applies(r, default_branch) is None]
    if unknown:
        repo_findings.append(Finding("RULESET_TARGET_UNVERIFIED", "error",
            "An active ruleset has no readable ref targeting conditions; applicability to the default branch is unverified.",
            {"ruleset_ids": [r.get("id") for r in unknown]}))
    if snapshot.get("protection_readable", True) and not protection.get("enabled", False) and not applicable:
        repo_findings.append(Finding("BRANCH_UNPROTECTED", "error",
            "Default branch has no active classic branch protection."))
    if not applicable and not protection.get("enabled", False):
        repo_findings.append(Finding("NO_ACTIVE_RULESET", "error",
            "No active repository ruleset was observed."))
    required, checks_configured = _required_checks(protection, applicable)
    approvals_required = _required_approvals(protection, applicable)
    if approvals_required is None or approvals_required < 1:
        repo_findings.append(Finding("REQUIRED_REVIEW_UNCONFIGURED", "error",
            "No mandatory independent pull-request approval is configured."))
    if not checks_configured:
        repo_findings.append(Finding("REQUIRED_CHECKS_UNCONFIGURED", "error",
            "No required CI checks are configured in the readable protection/ruleset snapshot."))

    graph, graph_findings = _dependency_graph(prs)
    overlap: Dict[int, List[Finding]] = {}
    files = {int(p["number"]): set(p.get("changed_files_list") or []) for p in prs if p.get("number") is not None}
    for i, left in enumerate(prs):
        ln = int(left.get("number", -1))
        for right in prs[i + 1:]:
            rn = int(right.get("number", -1))
            shared = sorted(files.get(ln, set()) & files.get(rn, set()))
            if shared and rn not in graph.get(ln, set()) and ln not in graph.get(rn, set()):
                for current, other in ((ln, rn), (rn, ln)):
                    overlap.setdefault(current, []).append(Finding("OVERLAPPING_FILE_SCOPE", "warning",
                        f"PR #{current} shares changed files with PR #{other}; review for duplicate or intentionally coupled work.",
                        {"other_pr": other, "shared_files": shared[:25]}))

    assessments: List[PullRequestAssessment] = []
    for pr in prs:
        number = int(pr.get("number", -1))
        head, base = pr.get("head") or {}, pr.get("base") or {}
        sha = str(head.get("sha") or pr.get("head_sha") or "")
        assessment = PullRequestAssessment(number, str(pr.get("title") or "(untitled)"), sha,
            str(base.get("ref") or pr.get("base_branch") or ""), str(pr.get("state") or "unknown"))
        assessment.findings.extend(overlap.get(number, []))
        if assessment.state != "open":
            assessment.findings.append(Finding("PR_NOT_OPEN", "error", "PR is not open."))
        if not sha:
            assessment.findings.append(Finding("HEAD_SHA_MISSING", "error",
                "PR head SHA is missing; check evidence cannot be bound to a commit."))
        if pr.get("draft"):
            assessment.findings.append(Finding("DRAFT_PR", "error", "Draft PR is not merge-ready."))
        mergeable = pr.get("mergeable")
        merge_state = str(pr.get("merge_state_status") or pr.get("mergeable_state") or "").upper()
        if mergeable is False or merge_state in {"DIRTY", "CONFLICTING", "BLOCKED"}:
            assessment.findings.append(Finding("MERGE_CONFLICT", "error",
                "GitHub reports merge conflicts or a blocked/dirty merge state.",
                {"mergeable": mergeable, "merge_state_status": merge_state}))
        elif mergeable is None or merge_state in {"UNKNOWN", "UNSTABLE"}:
            assessment.findings.append(Finding("MERGEABILITY_UNVERIFIED", "error",
                "Mergeability is unknown or unstable; refresh GitHub's mergeability calculation."))
        if pr.get("behind_base") is True or merge_state == "BEHIND" or int(pr.get("behind_by") or 0) > 0:
            assessment.findings.append(Finding("BRANCH_BEHIND_BASE", "error",
                "PR head is behind its base branch and must be updated/rebased before merge.",
                {"behind_by": pr.get("behind_by")}))
        if pr.get("duplicate_of"):
            assessment.findings.append(Finding("POSSIBLE_DUPLICATE", "warning",
                "PR is marked as a possible duplicate.", {"duplicate_of": pr["duplicate_of"]}))
        updated = _dt(pr.get("head_commit_at") or pr.get("updated_at"))
        if updated is None:
            assessment.findings.append(Finding("FRESHNESS_UNKNOWN", "warning",
                "PR head-commit/update timestamp is absent or invalid."))
        else:
            age = max(0, (now - updated).days)
            if age >= stale_days:
                assessment.findings.append(Finding("STALE_HEAD", "warning",
                    f"PR head has had no recorded commit for {age} days (threshold {stale_days}).",
                    {"age_days": age, "threshold_days": stale_days}))
        for dep in sorted(graph.get(number, set())):
            if dep in graph:
                dependency = next((p for p in prs if int(p.get("number", -1)) == dep), None)
                if dependency and dependency.get("merged") is not True:
                    assessment.findings.append(Finding("STACK_DEPENDENCY_OPEN", "warning",
                        f"Stack dependency PR #{dep} is not merged.", {"dependency": dep}))
        check_map = _check_map(pr)
        assessment.required_checks = sorted(required)
        latest_reviews = _latest_reviews(pr.get("reviews", []) or [])
        review_states = {login: str(review.get("state") or "PENDING").upper()
                         for login, review in latest_reviews.items()}
        approved = sum(state == "APPROVED" and str(latest_reviews[login].get("commit_id") or "") == sha
                       for login, state in review_states.items())
        if any(state == "CHANGES_REQUESTED" for state in review_states.values()):
            assessment.findings.append(Finding("CHANGES_REQUESTED", "error",
                "At least one reviewer's latest review requests changes.", {"review_states": review_states}))
        if approvals_required is None or approvals_required < 1:
            assessment.findings.append(Finding("REVIEW_GATE_UNDEFINED", "error",
                "Cannot establish the required independent-review threshold."))
        elif approved < approvals_required:
            assessment.findings.append(Finding("APPROVALS_INSUFFICIENT", "error",
                f"Only {approved} approval(s) bound to the current head SHA; {approvals_required} required.",
                {"approvals": approved, "required": approvals_required, "head_sha": sha}))
        for name in sorted(required):
            status = check_map.get(name)
            if status in {"success", "neutral"}:
                assessment.passed_checks.append(name)
            else:
                assessment.findings.append(Finding("REQUIRED_CHECK_NOT_PASSED", "error",
                    f"Required check '{name}' is missing or not successful on the supplied PR head.",
                    {"check": name, "status": status or "missing", "head_sha": sha}))
        if not checks_configured:
            assessment.findings.append(Finding("CI_GATE_UNDEFINED", "error",
                "Cannot establish a CI merge gate because required checks are not configured."))
        assessment.blocked = any(f.severity == "error" for f in assessment.findings) or bool(repo_findings)
        assessments.append(assessment)

    for finding in graph_findings:
        repo_findings.append(finding)
        if finding.code == "DEPENDENCY_CYCLE":
            for n in finding.evidence.get("cycle", []):
                for assessment in assessments:
                    if assessment.number == n:
                        assessment.findings.append(finding)
                        assessment.blocked = True
    return {"schema_version": "1.0", "generated_at": now.isoformat(),
        "policy": {"mode": "read-only", "merge_capability": False, "fail_closed": True, "stale_days": stale_days},
        "repository_blocked": bool(repo_findings),
        "repository_findings": [f.as_dict() for f in repo_findings],
        "pull_requests": [a.as_dict() for a in assessments],
        "summary": {"open_prs": len(assessments), "blocked_prs": sum(a.blocked for a in assessments),
            "ready_prs": sum(not a.blocked for a in assessments),
            "error_findings": sum(f.severity == "error" for f in repo_findings) +
                sum(f.severity == "error" for a in assessments for f in a.findings)}}
