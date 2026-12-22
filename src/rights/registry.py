"""Fail-closed asset/dependency rights registry.

Uses only the Python standard library. It inventories declared dependencies and
binary/media assets, validates provenance and approvals, and emits correction
or takedown intake records without silently changing rights decisions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

REGISTRY_RELATIVE = Path("src/rights/registry.json")
REQUIREMENT_RE = re.compile(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?\s*(.*)$")
APPROVED = "approved"
VALID_STATUSES = {"pending", "approved", "rejected", "needs_correction"}


def normalize_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _dependency_key(ecosystem: str, name: str) -> str:
    return ecosystem.lower() + ":" + normalize_name(name)


def discover_dependencies(root: Path, source_files: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    found: Dict[str, Dict[str, Any]] = {}
    for relative in source_files:
        path = root / relative
        if not path.is_file():
            continue
        if path.name == "package.json":
            data = _read_json(path)
            for section in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
                for name, version in data.get(section, {}).items():
                    key = _dependency_key("npm", name)
                    record = found.setdefault(key, {"id": key, "name": name, "ecosystem": "npm",
                                                     "version_specifier": str(version), "source_files": []})
                    if relative not in record["source_files"]:
                        record["source_files"].append(relative)
            continue
        if path.name.startswith("requirements") and path.suffix == ".txt":
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or line.startswith(("-", "git+", "http:", "https:")):
                    continue
                match = REQUIREMENT_RE.match(line)
                if not match:
                    continue
                name, version = match.groups()
                key = _dependency_key("pypi", name)
                record = found.setdefault(key, {"id": key, "name": name, "ecosystem": "pypi",
                                                 "version_specifier": version.strip(), "source_files": []})
                if relative not in record["source_files"]:
                    record["source_files"].append(relative)
    return found


def discover_assets(root: Path, roots: Sequence[str], extensions: Sequence[str]) -> Set[str]:
    allowed = {item.lower() for item in extensions}
    result: Set[str] = set()
    for relative in roots:
        folder = root / relative
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if path.suffix.lower() in allowed and (path.is_file() or path.is_symlink()):
                result.add(path.relative_to(root).as_posix())
    return result


def validate_registry(root: Path, strict: bool = True) -> Tuple[List[str], Dict[str, int]]:
    errors: List[str] = []
    manifest_path = root / REGISTRY_RELATIVE
    if not manifest_path.is_file():
        return [f"Registry not found: {REGISTRY_RELATIVE.as_posix()}"], {}
    try:
        manifest = _read_json(manifest_path)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Cannot read registry JSON: {exc}"], {}
    if manifest.get("schema_version") != 1:
        errors.append("schema_version must equal 1")
    for field in ("dependencies", "assets", "dependency_sources", "asset_roots", "asset_extensions"):
        if not isinstance(manifest.get(field), list):
            errors.append(f"{field} must be an array")
    if errors:
        return errors, {}

    dependency_records: Dict[str, Mapping[str, Any]] = {}
    asset_records: Dict[str, Mapping[str, Any]] = {}
    for kind, records, target in (("dependency", manifest["dependencies"], dependency_records),
                                  ("asset", manifest["assets"], asset_records)):
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                errors.append(f"{kind}[{index}] must be an object")
                continue
            record_id = str(record.get("id", "")).strip()
            if not record_id:
                errors.append(f"{kind}[{index}] is missing id")
                continue
            if record_id in target:
                errors.append(f"duplicate {kind} id: {record_id}")
            target[record_id] = record
            status = record.get("review_status", "pending")
            if status not in VALID_STATUSES:
                errors.append(f"{record_id}: invalid review_status {status!r}")
            if strict and status != APPROVED:
                errors.append(f"{record_id}: rights status is {status!r}, not approved")
            if status == APPROVED:
                for field in ("license_expression", "source_url", "evidence", "reviewed_by", "reviewed_at", "copyright", "attribution"):
                    if not str(record.get(field, "")).strip():
                        errors.append(f"{record_id}: approved record requires {field}")
                if str(record.get("license_expression", "")).strip().upper() in {"NOASSERTION", "UNKNOWN", "UNLICENSED"}:
                    errors.append(f"{record_id}: approved record has unresolved license expression")
            if kind == "asset":
                file_path = str(record.get("path", "")).strip()
                if not file_path:
                    errors.append(f"{record_id}: asset record requires path")
                elif not (root / file_path).is_file():
                    errors.append(f"{record_id}: asset path does not exist: {file_path}")
                candidate = root / file_path if file_path else root
                try:
                    candidate.resolve().relative_to(root.resolve())
                except ValueError:
                    errors.append(f"{record_id}: asset path escapes repository root: {file_path}")
                if candidate.is_symlink():
                    errors.append(f"{record_id}: symlink assets require manual review: {file_path}")
                expected = str(record.get("sha256", "")).strip()
                if expected and file_path and candidate.is_file() and not candidate.is_symlink():
                    actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
                    if actual.lower() != expected.lower():
                        errors.append(f"{record_id}: SHA-256 mismatch for {file_path}")

    discovered = discover_dependencies(root, manifest["dependency_sources"])
    for key, dependency in discovered.items():
        if key not in dependency_records:
            errors.append(f"unregistered dependency: {key} (from {', '.join(dependency['source_files'])})")
        else:
            registered = dependency_records[key]
            if str(registered.get("version_specifier", "")) != dependency["version_specifier"]:
                errors.append(f"{key}: version specifier differs from source manifest")
            if sorted(registered.get("source_files", [])) != sorted(dependency["source_files"]):
                errors.append(f"{key}: source_files differ from discovered dependency manifests")
    for key in dependency_records:
        if key not in discovered:
            errors.append(f"stale dependency record: {key}")

    discovered_assets = discover_assets(root, manifest["asset_roots"], manifest["asset_extensions"])
    registered_assets = {str(record.get("path", "")).strip() for record in asset_records.values()}
    for path in sorted(discovered_assets - registered_assets):
        errors.append(f"unregistered asset: {path}")
    for path in sorted(registered_assets - discovered_assets):
        if path:
            errors.append(f"stale asset record or path outside asset scan: {path}")

    counts = {
        "dependencies_discovered": len(discovered),
        "dependencies_registered": len(dependency_records),
        "assets_discovered": len(discovered_assets),
        "assets_registered": len(asset_records),
        "unresolved_reviews": sum(1 for item in list(dependency_records.values()) + list(asset_records.values())
                                  if item.get("review_status", "pending") != APPROVED),
        "errors": len(errors),
    }
    return errors, counts


def create_case(root: Path, case_type: str, subject: str, source_url: str,
                reason: str, contact: str, output: str = "") -> Path:
    if case_type not in {"takedown", "correction", "license-claim"}:
        raise ValueError("case_type must be takedown, correction, or license-claim")
    if not subject.strip() or not reason.strip():
        raise ValueError("subject and reason are required")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_subject = re.sub(r"[^a-zA-Z0-9-]+", "-", subject).strip("-").lower()[:36] or "item"
    destination = (root / output) if output else root / "src/rights/requests" / f"{stamp}-{case_type}-{safe_subject}.json"
    try:
        destination.resolve().relative_to(root.resolve())
    except ValueError:
        raise ValueError("case output must remain inside the repository root") from None
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "case_id": f"HF-RIGHTS-{stamp}",
        "case_type": case_type,
        "status": "received",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "subject": subject.strip(),
        "source_url": source_url.strip(),
        "reason": reason.strip(),
        "requester_contact": contact.strip(),
        "triage": {"owner": "", "received_acknowledged_at": "", "decision": "pending",
                   "decision_reason": "", "evidence": [], "affected_paths": []},
        "resolution": {"action": "pending", "completed_at": "", "verification": "",
                       "requester_notified_at": ""},
        "audit": [{"event": "case_created", "at": datetime.now(timezone.utc).isoformat()}],
    }
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the HeavenzFire rights registry.")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="validate inventory, provenance, approvals, and hashes")
    check.add_argument("--root", default=".")
    check.add_argument("--allow-pending", action="store_true",
                       help="report pending reviews without failing solely for their status")
    intake = sub.add_parser("new-case", help="create a takedown/correction intake record")
    intake.add_argument("--root", default=".")
    intake.add_argument("--type", required=True, choices=("takedown", "correction", "license-claim"))
    intake.add_argument("--subject", required=True)
    intake.add_argument("--source-url", default="")
    intake.add_argument("--reason", required=True)
    intake.add_argument("--contact", default="")
    intake.add_argument("--output", default="")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    if args.command == "check":
        errors, counts = validate_registry(root, strict=not args.allow_pending)
        print(json.dumps(counts, indent=2, sort_keys=True))
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1 if errors else 0
    try:
        created = create_case(root, args.type, args.subject, args.source_url,
                              args.reason, args.contact, args.output)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(created.relative_to(root).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
