import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "github-automation"))
from client import GitHubAPIError, collect_snapshot


class FakeClient:
    def __init__(self, protection_error=False):
        self.calls = []
        self.protection_error = protection_error

    def get(self, path):
        self.calls.append(path)
        if path == "/repos/acme/project":
            return {"default_branch": "main"}
        if path == "/repos/acme/project/rulesets?per_page=100&page=1":
            return [{"id": 7, "enforcement": "disabled"}]
        if path == "/repos/acme/project/pulls?state=open&per_page=100&page=1":
            return [{"number": 4, "head": {"sha": "deadbeef"}, "base": {"ref": "main"},
                     "mergeable": True, "mergeable_state": "clean"}]
        if path == "/repos/acme/project/branches/main":
            return {"protected": False}
        if path == "/repos/acme/project/pulls/4/files?per_page=100&page=1":
            return [{"filename": "src/a.py"}]
        if path == "/repos/acme/project/pulls/4/reviews?per_page=100&page=1":
            return [{"user": {"login": "reviewer"}, "state": "APPROVED", "submitted_at": "2026-12-12T00:00:00Z"}]
        if path == "/repos/acme/project/commits/deadbeef":
            return {"commit": {"committer": {"date": "2026-12-12T00:00:00Z"}}}
        if path == "/repos/acme/project/commits/deadbeef/check-runs":
            return {"check_runs": [{"name": "unit", "status": "completed", "conclusion": "success"}]}
        if path == "/repos/acme/project/commits/deadbeef/statuses":
            return []
        if path == "/repos/acme/project/compare/main...deadbeef":
            return {"ahead_by": 1, "behind_by": 0}
        if path.endswith("/protection") and self.protection_error:
            raise GitHubAPIError("HTTP 403 Resource not accessible by integration")
        raise AssertionError("Unexpected request: " + path)

    def paginate(self, path, **kwargs):
        separator = "&" if "?" in path else "?"
        url = path + separator + "per_page=100&page=1"
        self.calls.append(url)
        return self.get(url)


def test_collector_uses_only_read_routes_and_collects_head_evidence():
    client = FakeClient()
    snapshot = collect_snapshot("acme", "project", client=client)
    pr = snapshot["pull_requests"][0]
    assert snapshot["default_branch"] == "main"
    assert pr["changed_files_list"] == ["src/a.py"]
    assert pr["reviews"][0]["state"] == "APPROVED"
    assert pr["head_commit_at"] == "2026-12-12T00:00:00Z"
    assert pr["check_runs"][0]["conclusion"] == "success"
    assert pr["behind_by"] == 0
    assert all(not any(method in call for method in ("/merge", "/contents")) for call in client.calls)


def test_unprotected_branch_metadata_does_not_require_protection_endpoint():
    client = FakeClient(protection_error=True)
    snapshot = collect_snapshot("acme", "project", client=client)
    assert snapshot["protection"] == {"enabled": False}
    assert snapshot["protection_readable"] is True
    assert not any(call.endswith("/protection") for call in client.calls)
