# Copyright (c) Zachary Dakota Hulse. All rights reserved.
# HeavenzFire UnifiedField — Owned WebMCP Tool Registry v1.0.0
"""Local-first, fail-closed registry for signed and independently authorized tools."""
import base64, hashlib, json, os, re, time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional
AUTHOR = "Zachary Dakota Hulse"
REGISTRY_VERSION = "1.0.0"
VALID_VERDICTS = {-1, 0, 1}

class RegistryError(ValueError):
    """A registry invariant was violated."""

def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

def canonical_manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    payload = dict(manifest)
    payload.pop("signature", None)
    return _canonical(payload)

def schema_digest(schema: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(schema)).hexdigest()

def _safe_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
        raise RegistryError("invalid tool id or version")
    return value

def _verify_ed25519(public_key_b64: str, signature_b64: str, payload: bytes) -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        key = Ed25519PublicKey.from_public_bytes(base64.b64decode(public_key_b64, validate=True))
        key.verify(base64.b64decode(signature_b64, validate=True), payload)
        return True
    except Exception:
        return False

class Registry:
    """Filesystem-backed local registry with independent quorum and deny-by-default execution."""
    def __init__(self, root: str, trusted_signers: Mapping[str, str], approval_layers: Iterable[str],
                 signature_verifier: Optional[Callable[[str, str, bytes], bool]] = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.manifests_dir, self.state_dir = self.root / "manifests", self.root / "state"
        self.manifests_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = self.root / "evidence.jsonl"
        self.trusted_signers = dict(trusted_signers)
        self.approval_layers = set(approval_layers)
        self.signature_verifier = signature_verifier or _verify_ed25519
        if len(self.approval_layers) < 2:
            raise RegistryError("at least two independent approval layers are required")

    def _record(self, event: str, data: Mapping[str, Any]) -> None:
        row = {"author": AUTHOR, "registry_version": REGISTRY_VERSION, "event": event,
               "timestamp_unix": int(time.time()), **dict(data)}
        with self.ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    def _path(self, directory: Path, tool_id: str, version: str) -> Path:
        return directory / (_safe_id(tool_id) + "@" + _safe_id(version) + ".json")

    def _load_state(self, tool_id: str, version: str) -> Dict[str, Any]:
        path = self._path(self.state_dir, tool_id, version)
        if not path.exists():
            raise RegistryError("tool version is not registered")
        return json.loads(path.read_text(encoding="utf-8"))

    def _save_state(self, tool_id: str, version: str, state: Mapping[str, Any]) -> None:
        self._path(self.state_dir, tool_id, version).write_text(
            json.dumps(state, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    def _verify_dependencies(self, dependencies: Mapping[str, Any]) -> None:
        for name, item in dependencies.items():
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise RegistryError("dependency must pin local path and sha256: " + str(name))
            expected = item.get("sha256", "")
            if not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise RegistryError("invalid dependency digest: " + str(name))
            candidate = (self.root / item["path"]).resolve()
            if os.path.commonpath([str(self.root), str(candidate)]) != str(self.root):
                raise RegistryError("dependency path escapes registry root")
            if not candidate.is_file() or candidate.is_symlink():
                raise RegistryError("dependency missing or not a regular local file: " + str(name))
            if hashlib.sha256(candidate.read_bytes()).hexdigest() != expected:
                raise RegistryError("dependency integrity mismatch: " + str(name))

    def register(self, manifest: Mapping[str, Any]) -> str:
        item = dict(manifest)
        required = ("tool_id", "version", "owner", "provenance", "signer_key_id", "signature",
                    "capability", "schema_version", "schema", "schema_sha256",
                    "permission_scopes", "sandbox", "dependencies")
        missing = [key for key in required if key not in item]
        if missing:
            raise RegistryError("manifest missing fields: " + ", ".join(missing))
        tool_id, version = _safe_id(item["tool_id"]), _safe_id(item["version"])
        if not isinstance(item["owner"], str) or not item["owner"].strip():
            raise RegistryError("owner provenance is required")
        if not isinstance(item["provenance"], dict) or not item["provenance"].get("source"):
            raise RegistryError("provenance source is required")
        if not isinstance(item["capability"], dict) or not item["capability"].get("semantic_id"):
            raise RegistryError("semantic capability binding is required")
        if not isinstance(item["schema"], dict) or not isinstance(item["schema_version"], str):
            raise RegistryError("versioned JSON schema is required")
        if schema_digest(item["schema"]) != item["schema_sha256"]:
            raise RegistryError("schema digest mismatch")
        scopes = item["permission_scopes"]
        if not isinstance(scopes, list) or not scopes or any(not isinstance(x, str) or not x for x in scopes):
            raise RegistryError("explicit permission scopes are required")
        sandbox = item["sandbox"]
        if not isinstance(sandbox, dict) or sandbox.get("network") is not False:
            raise RegistryError("sandbox must explicitly disable network")
        if sandbox.get("filesystem") not in ("none", "read-only", "scoped"):
            raise RegistryError("sandbox filesystem boundary is invalid")
        public_key = self.trusted_signers.get(item["signer_key_id"])
        if not public_key or not self.signature_verifier(public_key, item["signature"], canonical_manifest_bytes(item)):
            raise RegistryError("manifest signature is untrusted or invalid")
        if not isinstance(item["dependencies"], dict):
            raise RegistryError("dependencies must be a pinned mapping")
        self._verify_dependencies(item["dependencies"])
        path = self._path(self.manifests_dir, tool_id, version)
        if path.exists():
            raise RegistryError("immutable tool version already registered")
        path.write_text(json.dumps(item, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        self._save_state(tool_id, version, {"status": "pending", "approvals": {}, "reason": None,
            "tool_id": tool_id, "version": version, "schema_sha256": item["schema_sha256"]})
        self._record("registered_pending", {"tool_id": tool_id, "version": version,
            "owner": item["owner"], "schema_sha256": item["schema_sha256"]})
        return "pending"

    def record_verdict(self, tool_id: str, version: str, layer_id: str, verdict: int,
                       evidence_ref: str) -> str:
        if layer_id not in self.approval_layers:
            raise RegistryError("approval layer is not in configured independent trust set")
        if verdict not in VALID_VERDICTS or not evidence_ref:
            raise RegistryError("verdict must be -1, 0, or +1 and include evidence")
        state = self._load_state(tool_id, version)
        if state["status"] in ("revoked", "quarantined"):
            raise RegistryError("revoked or quarantined tool cannot be approved")
        new = {"verdict": verdict, "evidence_ref": evidence_ref}
        if layer_id in state["approvals"] and state["approvals"][layer_id] != new:
            raise RegistryError("approval layer already submitted a verdict")
        state["approvals"][layer_id] = new
        verdicts = [row["verdict"] for row in state["approvals"].values()]
        if -1 in verdicts:
            state["status"], state["reason"] = "quarantined", "independent rejection"
        elif sum(value == 1 for value in verdicts) >= 2:
            state["status"], state["reason"] = "authorized", None
        else:
            state["status"], state["reason"] = "pending", "insufficient independent +1 verdicts"
        self._save_state(tool_id, version, state)
        self._record("verdict_recorded", {"tool_id": tool_id, "version": version,
            "layer_id": layer_id, "verdict": verdict, "evidence_ref": evidence_ref, "status": state["status"]})
        return state["status"]

    def revoke(self, tool_id: str, version: str, reason: str) -> None:
        if not reason.strip():
            raise RegistryError("revocation reason is required")
        state = self._load_state(tool_id, version)
        state["status"], state["reason"] = "revoked", reason
        self._save_state(tool_id, version, state)
        self._record("revoked", {"tool_id": tool_id, "version": version, "reason": reason})

    def quarantine(self, tool_id: str, version: str, reason: str) -> None:
        if not reason.strip():
            raise RegistryError("quarantine reason is required")
        state = self._load_state(tool_id, version)
        state["status"], state["reason"] = "quarantined", reason
        self._save_state(tool_id, version, state)
        self._record("quarantined", {"tool_id": tool_id, "version": version, "reason": reason})

    def authorize_execution(self, tool_id: str, version: str, requested_scope: str,
                            arguments: Mapping[str, Any]) -> Dict[str, Any]:
        state = self._load_state(tool_id, version)
        if state["status"] != "authorized":
            raise RegistryError("tool is not independently authorized")
        manifest = json.loads(self._path(self.manifests_dir, tool_id, version).read_text(encoding="utf-8"))
        if requested_scope not in manifest["permission_scopes"]:
            raise RegistryError("requested permission scope is not granted")
        if schema_digest(manifest["schema"]) != state["schema_sha256"]:
            raise RegistryError("registered schema has changed")
        self._verify_dependencies(manifest["dependencies"])
        schema = manifest["schema"]
        for field in schema.get("required", []):
            if field not in arguments:
                raise RegistryError("missing required argument: " + str(field))
        for field, value in arguments.items():
            spec = schema.get("properties", {}).get(field)
            if spec is None:
                if schema.get("additionalProperties") is False:
                    raise RegistryError("unknown argument: " + str(field))
                continue
            expected = spec.get("type")
            actual = ("boolean" if isinstance(value, bool) else "integer" if isinstance(value, int)
                else "number" if isinstance(value, float) else "string" if isinstance(value, str)
                else "array" if isinstance(value, list) else "object" if isinstance(value, dict) else "null")
            if expected and actual != expected and not (expected == "number" and actual == "integer"):
                raise RegistryError("argument type mismatch: " + str(field))
        self._record("execution_authorized", {"tool_id": tool_id, "version": version, "scope": requested_scope})
        return {"tool_id": tool_id, "version": version, "owner": manifest["owner"],
            "capability": manifest["capability"], "schema_version": manifest["schema_version"],
            "schema_sha256": state["schema_sha256"], "permission_scope": requested_scope,
            "sandbox": manifest["sandbox"], "network_allowed": False,
            "arguments": dict(arguments), "execution_permitted": True}
