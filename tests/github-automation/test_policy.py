from datetime import datetime, timezone

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "github-automation"))
from policy import evaluate_repository

NOW = datetime(2026, 12, 13, tzinfo=timezone.utc)


def baseline(**overrides):
    pr = {"number": 10, "title": "feature", "state": "open", "draft": False,
          "head": {"sha": "abc123"}, "base": {"ref": "main"}, "mergeable": True,
          "merge_state_status": "CLEAN", "updated_at": "2026-12-12T00:00:00Z",
          "check_runs": [{"name": "unit", "status": "completed", "conclusion": "success"}],
          "statuses": [], "reviews": [{"user": {"login": "independent-reviewer"},
          "state": "APPROVED", "submitted_at": "2026-12-12T01:00:00Z", "commit_id": "abc123"}]}
    pr.update(overrides)
    return {"pull_requests": [pr], "protection": {"enabled": True,
            "required_status_checks": {"strict": True, "contexts": ["unit"], "checks": []},
            "required_pull_request_reviews": {"required_approving_review_count": 1}},
            "protection_readable": True, "rulesets": []}


def test_clean_pr_passes_only_when_required_check_is_green():
    report = evaluate_repository(baseline(), now=NOW)
    assert report["summary"]["ready_prs"] == 1
    assert report["pull_requests"][0]["blocked"] is False


def test_missing_required_check_fails_closed():
    report = evaluate_repository(baseline(check_runs=[]), now=NOW)
    assert report["pull_requests"][0]["blocked"] is True
    assert any(x["code"] == "REQUIRED_CHECK_NOT_PASSED" for x in report["pull_requests"][0]["findings"])


def test_failure_on_head_blocks_even_when_mergeable():
    pr = baseline()["pull_requests"][0]
    pr["check_runs"] = [{"name": "unit", "status": "completed", "conclusion": "failure"}]
    report = evaluate_repository({**baseline(), "pull_requests": [pr]}, now=NOW)
    assert report["pull_requests"][0]["blocked"]


def test_dirty_or_unknown_mergeability_blocks():
    for mergeable, state in [(False, "DIRTY"), (None, "UNKNOWN"), (True, "BLOCKED")]:
        report = evaluate_repository(baseline(mergeable=mergeable, merge_state_status=state), now=NOW)
        assert report["pull_requests"][0]["blocked"]


def test_unprotected_default_branch_blocks_repository():
    snap = baseline()
    snap["protection"] = {"enabled": False}
    report = evaluate_repository(snap, now=NOW)
    assert report["repository_blocked"]
    assert {f["code"] for f in report["repository_findings"]} >= {"BRANCH_UNPROTECTED", "NO_ACTIVE_RULESET", "REQUIRED_CHECKS_UNCONFIGURED"}


def test_unreadable_protection_is_not_misreported_as_unprotected():
    snap = baseline()
    snap["protection_readable"] = False
    report = evaluate_repository(snap, now=NOW)
    codes = {f["code"] for f in report["repository_findings"]}
    assert "PROTECTION_UNVERIFIED" in codes
    assert "BRANCH_UNPROTECTED" not in codes


def test_stale_pr_is_flagged():
    report = evaluate_repository(baseline(updated_at="2026-10-01T00:00:00Z"), now=NOW)
    assert any(x["code"] == "STALE_HEAD" for x in report["pull_requests"][0]["findings"])


def test_stack_dependency_and_cycle_detection():
    snap = baseline()
    a = snap["pull_requests"][0]
    a["body"] = "Depends on #11"
    b = dict(a, number=11, title="second", body="Stacked on #10")
    snap["pull_requests"] = [a, b]
    report = evaluate_repository(snap, now=NOW)
    assert any(x["code"] == "DEPENDENCY_CYCLE" for x in report["repository_findings"])
    assert all(pr["blocked"] for pr in report["pull_requests"])


def test_draft_and_behind_base_are_not_ready():
    report = evaluate_repository(baseline(draft=True, behind_base=True, behind_by=3), now=NOW)
    pr = report["pull_requests"][0]
    assert pr["blocked"]
    assert {f["code"] for f in pr["findings"]} >= {"DRAFT_PR", "BRANCH_BEHIND_BASE"}


def test_absent_head_sha_cannot_bind_ci_evidence():
    report = evaluate_repository(baseline(head={"sha": ""}), now=NOW)
    assert any(f["code"] == "HEAD_SHA_MISSING" for f in report["pull_requests"][0]["findings"])


def test_no_required_check_policy_blocks_even_if_optional_checks_pass():
    snap = baseline()
    snap["protection"] = {"enabled": True, "required_status_checks": None}
    report = evaluate_repository(snap, now=NOW)
    assert report["pull_requests"][0]["blocked"]
    assert any(f["code"] == "CI_GATE_UNDEFINED" for f in report["pull_requests"][0]["findings"])


def test_ruleset_required_checks_are_supported():
    snap = baseline()
    snap["protection"] = {"enabled": False}
    snap["rulesets"] = [{"enforcement": "active",
        "conditions": {"ref_name": {"include": ["refs/heads/main"], "exclude": []}},
        "rules": [{"type": "required_status_checks",
        "parameters": {"required_status_checks": [{"context": "unit"}]}},
        {"type": "pull_request", "parameters": {"required_approving_review_count": 1}}]}]
    report = evaluate_repository(snap, now=NOW)
    assert report["pull_requests"][0]["blocked"] is False
    assert report["repository_blocked"] is False


def test_active_ruleset_not_targeting_default_branch_does_not_protect_it():
    snap = baseline()
    snap["protection"] = {"enabled": False}
    snap["rulesets"] = [{"enforcement": "active",
        "conditions": {"ref_name": {"include": ["refs/heads/release/*"], "exclude": []}},
        "rules": [{"type": "required_status_checks",
        "parameters": {"required_status_checks": [{"context": "unit"}]}},
        {"type": "pull_request", "parameters": {"required_approving_review_count": 1}}]}]
    report = evaluate_repository(snap, now=NOW)
    assert report["repository_blocked"]
    assert any(f["code"] == "BRANCH_UNPROTECTED" for f in report["repository_findings"])


def test_active_ruleset_without_target_conditions_is_unverified():
    snap = baseline()
    snap["protection"] = {"enabled": False}
    snap["rulesets"] = [{"enforcement": "active", "rules": []}]
    report = evaluate_repository(snap, now=NOW)
    assert any(f["code"] == "RULESET_TARGET_UNVERIFIED" for f in report["repository_findings"])


def test_overlapping_file_scope_is_flagged_without_claiming_duplicate():
    snap = baseline()
    first = snap["pull_requests"][0]
    first["changed_files_list"] = ["src/a.py", "src/shared.py"]
    second = dict(first, number=11, title="different change", changed_files_list=["src/shared.py", "src/b.py"])
    snap["pull_requests"] = [first, second]
    report = evaluate_repository(snap, now=NOW)
    findings = [f for pr in report["pull_requests"] for f in pr["findings"]]
    assert sum(f["code"] == "OVERLAPPING_FILE_SCOPE" for f in findings) == 2
    assert not any(f["code"] == "POSSIBLE_DUPLICATE" for f in findings)


def test_missing_required_approval_blocks_pr():
    report = evaluate_repository(baseline(reviews=[]), now=NOW)
    assert report["pull_requests"][0]["blocked"]
    assert any(f["code"] == "APPROVALS_INSUFFICIENT" for f in report["pull_requests"][0]["findings"])


def test_latest_changes_requested_review_overrides_earlier_approval():
    reviews = [
        {"user": {"login": "reviewer"}, "state": "APPROVED", "submitted_at": "2026-12-10T00:00:00Z", "commit_id": "abc123"},
        {"user": {"login": "reviewer"}, "state": "CHANGES_REQUESTED", "submitted_at": "2026-12-12T00:00:00Z", "commit_id": "abc123"},
    ]
    report = evaluate_repository(baseline(reviews=reviews), now=NOW)
    codes = {f["code"] for f in report["pull_requests"][0]["findings"]}
    assert "CHANGES_REQUESTED" in codes
    assert "APPROVALS_INSUFFICIENT" in codes


def test_stack_relationship_is_inferred_from_base_branch():
    snap = baseline()
    first = snap["pull_requests"][0]
    first["head"]["ref"] = "feature/base-layer"
    second = dict(first, number=11, title="stacked change", head={"sha": "def456", "ref": "feature/top-layer"}, base={"ref": "feature/base-layer"})
    snap["pull_requests"] = [first, second]
    report = evaluate_repository(snap, now=NOW)
    assert any(f["code"] == "STACK_DEPENDENCY_OPEN" for f in report["pull_requests"][1]["findings"])


def test_invalid_stale_threshold_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        evaluate_repository(baseline(), now=NOW, stale_days=0)


def test_empty_ruleset_check_rule_does_not_count_as_a_ci_gate():
    snap = baseline()
    snap["protection"] = {"enabled": False}
    snap["rulesets"] = [{"enforcement": "active",
        "conditions": {"ref_name": {"include": ["refs/heads/main"], "exclude": []}},
        "rules": [{"type": "required_status_checks", "parameters": {"required_status_checks": []}},
        {"type": "pull_request", "parameters": {"required_approving_review_count": 1}}]}]
    report = evaluate_repository(snap, now=NOW)
    assert report["pull_requests"][0]["blocked"]
    assert any(f["code"] == "CI_GATE_UNDEFINED" for f in report["pull_requests"][0]["findings"])


def test_latest_check_run_controls_duplicate_context():
    runs = [
        {"name": "unit", "status": "completed", "conclusion": "success", "started_at": "2026-12-10T00:00:00Z"},
        {"name": "unit", "status": "completed", "conclusion": "failure", "started_at": "2026-12-12T00:00:00Z"},
    ]
    report = evaluate_repository(baseline(check_runs=runs), now=NOW)
    assert report["pull_requests"][0]["blocked"]
    assert any(f["code"] == "REQUIRED_CHECK_NOT_PASSED" for f in report["pull_requests"][0]["findings"])


def test_conflicting_undated_check_runs_fail_closed():
    runs = [
        {"name": "unit", "status": "completed", "conclusion": "success"},
        {"name": "unit", "status": "completed", "conclusion": "failure"},
    ]
    report = evaluate_repository(baseline(check_runs=runs), now=NOW)
    assert report["pull_requests"][0]["blocked"]


def test_approval_on_old_commit_does_not_satisfy_current_head_gate():
    reviews = [{"user": {"login": "reviewer"}, "state": "APPROVED",
                "submitted_at": "2026-12-12T01:00:00Z", "commit_id": "old-sha"}]
    report = evaluate_repository(baseline(reviews=reviews), now=NOW)
    assert report["pull_requests"][0]["blocked"]
    assert any(f["code"] == "APPROVALS_INSUFFICIENT" for f in report["pull_requests"][0]["findings"])
