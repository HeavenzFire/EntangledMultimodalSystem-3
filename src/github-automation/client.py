"""Minimal read-only GitHub REST client. No write methods are intentionally exposed."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Mapping, Optional


class GitHubAPIError(RuntimeError):
    pass


class GitHubReadOnlyClient:
    def __init__(self, token: Optional[str] = None, *, timeout: float = 20.0) -> None:
        self.token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        self.timeout = timeout

    def get(self, path_or_url: str) -> Any:
        url = path_or_url if path_or_url.startswith("https://api.github.com/") else \
            "https://api.github.com" + (path_or_url if path_or_url.startswith("/") else "/" + path_or_url)
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                   "User-Agent": "HeavenzFire-Agent20-GitHub-Automation"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise GitHubAPIError(f"GitHub GET {url} returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise GitHubAPIError(f"GitHub GET {url} failed: {exc}") from exc

    def paginate(self, path: str, *, per_page: int = 100, max_pages: int = 10) -> List[Mapping[str, Any]]:
        results: List[Mapping[str, Any]] = []
        for page in range(1, max_pages + 1):
            separator = "&" if "?" in path else "?"
            batch = self.get(f"{path}{separator}per_page={per_page}&page={page}")
            if not isinstance(batch, list):
                raise GitHubAPIError(f"Expected list response for {path}; got {type(batch).__name__}")
            results.extend(batch)
            if len(batch) < per_page:
                break
        return results


def collect_snapshot(owner: str, repo: str, *, client: Optional[GitHubReadOnlyClient] = None) -> Dict[str, Any]:
    client = client or GitHubReadOnlyClient()
    root = f"/repos/{owner}/{repo}"
    repository = client.get(root)
    default_branch = str(repository.get("default_branch") or "main")
    pull_requests = client.paginate(root + "/pulls?state=open")
    rulesets = client.paginate(root + "/rulesets")
    for ruleset in rulesets:
        if str(ruleset.get("enforcement", "")).lower() == "active" and ruleset.get("id"):
            try:
                ruleset.update(client.get(root + "/rulesets/" + str(ruleset["id"])))
            except GitHubAPIError as exc:
                ruleset["detail_read_error"] = str(exc)
    protection_readable = True
    try:
        branch = client.get(root + "/branches/" + urllib.parse.quote(default_branch, safe=""))
        if branch.get("protected", False):
            protection = {"enabled": True, **(client.get(root + "/branches/" +
                urllib.parse.quote(default_branch, safe="") + "/protection") or {})}
        else:
            protection = {"enabled": False}
    except GitHubAPIError:
        protection = {}
        protection_readable = False
    for pr in pull_requests:
        sha = (pr.get("head") or {}).get("sha")
        base_ref = (pr.get("base") or {}).get("ref")
        if not sha:
            continue
        try:
            pr["reviews"] = client.paginate(f"{root}/pulls/{pr['number']}/reviews")
        except GitHubAPIError:
            pr["reviews"] = []
            pr["reviews_read_error"] = True
        try:
            pr["changed_files_list"] = [f.get("filename") for f in client.paginate(
                f"{root}/pulls/{pr['number']}/files") if f.get("filename")]
        except GitHubAPIError:
            pr["changed_files_list"] = []
            pr["files_read_error"] = True
        try:
            head_commit = client.get(f"{root}/commits/{sha}").get("commit", {})
            pr["head_commit_at"] = ((head_commit.get("committer") or {}).get("date") or
                                     (head_commit.get("author") or {}).get("date"))
        except GitHubAPIError:
            pr["head_commit_at"] = None
        pr["merge_state_status"] = pr.get("mergeable_state") or "UNKNOWN"
        try:
            pr["check_runs"] = client.get(f"{root}/commits/{sha}/check-runs").get("check_runs", [])
        except GitHubAPIError as exc:
            pr["check_runs"] = []
            pr["checks_read_error"] = str(exc)
        try:
            status = client.get(f"{root}/commits/{sha}/statuses")
            pr["statuses"] = status if isinstance(status, list) else []
        except GitHubAPIError:
            pr["statuses"] = []
        if base_ref:
            try:
                comparison = client.get(f"{root}/compare/{urllib.parse.quote(base_ref, safe='')}...{sha}")
                pr["behind_by"] = comparison.get("behind_by", 0)
                pr["ahead_by"] = comparison.get("ahead_by", 0)
                pr["behind_base"] = int(pr["behind_by"] or 0) > 0
            except (GitHubAPIError, TypeError, ValueError):
                pr["behind_base"] = None
    return {"pull_requests": pull_requests, "protection": protection,
            "protection_readable": protection_readable, "rulesets": rulesets,
            "default_branch": default_branch}
