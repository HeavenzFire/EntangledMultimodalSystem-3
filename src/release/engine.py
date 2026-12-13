"""Deterministic release metadata, semantic versioning, and artifact verification."""
from __future__ import annotations
import hashlib, json, os, re, subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

class ReleaseError(RuntimeError):
    """Release evidence is incomplete or invalid."""

@dataclass(frozen=True)
class SemanticVersion:
    major: int
    minor: int
    patch: int
    prerelease: Optional[str] = None
    build: Optional[str] = None
    _PATTERN = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([0-9A-Za-z.-]+))?(?:\+([0-9A-Za-z.-]+))?$")

    @classmethod
    def parse(cls, value: str) -> "SemanticVersion":
        m = cls._PATTERN.fullmatch(value.strip().removeprefix("v"))
        if not m: raise ReleaseError("Version must follow SemVer 2.0.0 syntax.")
        a,b,c,pre,build = m.groups()
        if pre and any(x.isdigit() and len(x)>1 and x.startswith("0") for x in pre.split(".")):
            raise ReleaseError("Numeric prerelease identifiers cannot have leading zeroes.")
        return cls(int(a),int(b),int(c),pre,build)

    def __str__(self):
        v=f"{self.major}.{self.minor}.{self.patch}"
        return v+(f"-{self.prerelease}" if self.prerelease else "")+(f"+{self.build}" if self.build else "")

    def bump(self, level: str):
        if level=="major": return SemanticVersion(self.major+1,0,0)
        if level=="minor": return SemanticVersion(self.major,self.minor+1,0)
        if level=="patch": return SemanticVersion(self.major,self.minor,self.patch+1)
        raise ReleaseError(f"Unsupported bump level: {level}")

_CONVENTIONAL = re.compile(r"^(?P<type>[a-z][a-z0-9-]*)(?:\((?P<scope>[^)]+)\))?(?P<breaking>!)?:\s+(?P<subject>.+)$")

def classify_bump(messages: Iterable[str]) -> str:
    level="none"
    for message in messages:
        lines=message.strip().splitlines()
        if not lines: continue
        m=_CONVENTIONAL.match(lines[0])
        if (m and m.group("breaking")) or any(x.strip().startswith("BREAKING CHANGE:") for x in lines[1:]): return "major"
        if m and m.group("type")=="feat": level="minor"
        elif m and m.group("type")=="fix" and level=="none": level="patch"
    return level

def _git(root: Path, *args: str) -> str:
    try: return subprocess.run(["git","-C",str(root),*args],check=True,capture_output=True,text=True,encoding="utf-8").stdout.strip()
    except (OSError,subprocess.CalledProcessError) as e: raise ReleaseError(f"Git evidence unavailable: {getattr(e,'stderr','') or e}") from e

def git_commit_messages(root: Path, from_ref: str, to_ref: str="HEAD") -> list[str]:
    if not from_ref or from_ref.startswith("-") or to_ref.startswith("-"): raise ReleaseError("Git refs must be explicit revision names.")
    raw=_git(root,"log","--format=%B%x00",f"{from_ref}..{to_ref}")
    return [x.strip() for x in raw.split("\x00") if x.strip()]

def build_changelog(messages: Iterable[str], version: str) -> str:
    SemanticVersion.parse(version)
    groups={"Breaking Changes":[],"Features":[],"Fixes":[],"Other Changes":[]}
    for message in messages:
        lines=message.strip().splitlines()
        if not lines: continue
        m=_CONVENTIONAL.match(lines[0])
        breaking=(m and m.group("breaking")) or any(x.strip().startswith("BREAKING CHANGE:") for x in lines[1:])
        group="Breaking Changes" if breaking else ("Features" if m and m.group("type")=="feat" else ("Fixes" if m and m.group("type")=="fix" else "Other Changes"))
        subject=m.group("subject") if m else lines[0]
        scope=f"**{m.group('scope')}:** " if m and m.group("scope") else ""
        groups[group].append(f"- {scope}{subject}")
    out=[f"# {version}",""]
    for title,items in groups.items():
        if items: out.extend([f"## {title}",*sorted(set(items)),""])
    if len(out)==2: out.extend(["No commit evidence supplied.",""])
    return "\n".join(out).rstrip()+"\n"

@dataclass(frozen=True)
class ArtifactRecord:
    path: str
    size: int
    sha256: str

def _safe(root: Path, item: Path):
    root=root.resolve()
    raw=(root/item) if not item.is_absolute() else item
    if raw.is_symlink(): raise ReleaseError(f"Artifact must not be a symlink: {item}")
    candidate=raw.resolve()
    try: relative=candidate.relative_to(root)
    except ValueError as e: raise ReleaseError(f"Artifact escapes release root: {item}") from e
    if not candidate.is_file(): raise ReleaseError(f"Artifact must be a regular file: {item}")
    return candidate,relative.as_posix()

def build_manifest(root: Path, artifacts: Sequence[Path], version: str, commit: str, source_date_epoch: Optional[int]=None) -> dict:
    SemanticVersion.parse(version)
    if not re.fullmatch(r"[0-9a-f]{7,64}",commit): raise ReleaseError("commit must be a hexadecimal Git object ID.")
    epoch=os.environ.get("SOURCE_DATE_EPOCH") if source_date_epoch is None else str(source_date_epoch)
    if epoch is None or not epoch.isdigit(): raise ReleaseError("SOURCE_DATE_EPOCH must be a non-negative integer.")
    records=[]; seen=set()
    for item in artifacts:
        path,rel=_safe(root,Path(item))
        if rel in seen: raise ReleaseError(f"Duplicate artifact path: {rel}")
        seen.add(rel); h=hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
        records.append(asdict(ArtifactRecord(rel,path.stat().st_size,h.hexdigest())))
    if not records: raise ReleaseError("A release manifest must contain at least one artifact.")
    return {"schema":"heavenzfire.release-manifest/v1","version":version,"commit":commit.lower(),"source_date_epoch":int(epoch),"artifacts":sorted(records,key=lambda x:x["path"])}

def canonical_json(value: Mapping) -> bytes:
    return (json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False)+"\n").encode()

def verify_manifest(root: Path, manifest: Mapping) -> list[str]:
    if manifest.get("schema")!="heavenzfire.release-manifest/v1": raise ReleaseError("Unsupported manifest schema.")
    SemanticVersion.parse(str(manifest.get("version","")))
    records=manifest.get("artifacts")
    if not isinstance(records,list) or not records: raise ReleaseError("Manifest has no artifact records.")
    errors=[]
    for r in records:
        if not isinstance(r,dict):
            errors.append("Malformed artifact record")
            continue
        try:
            path,rel=_safe(root,Path(str(r["path"])))
            if rel!=r["path"]: raise ReleaseError("Artifact path is not canonical.")
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if path.stat().st_size!=r["size"]: errors.append(f"{rel}: size mismatch")
            if digest!=r["sha256"]: errors.append(f"{rel}: SHA-256 mismatch")
        except (KeyError,OSError,ReleaseError) as e: errors.append(f"{r.get('path','<unknown>')}: {e}")
    return errors

def sign_manifest(manifest: Path, private_key: Path, signature: Path):
    try: subprocess.run(["openssl","dgst","-sha256","-sign",str(private_key),"-out",str(signature),str(manifest)],check=True,capture_output=True,text=True)
    except (OSError,subprocess.CalledProcessError) as e: raise ReleaseError(f"Signing failed: {e}") from e

def verify_signature(manifest: Path, public_key: Path, signature: Path):
    try: subprocess.run(["openssl","dgst","-sha256","-verify",str(public_key),"-signature",str(signature),str(manifest)],check=True,capture_output=True,text=True)
    except (OSError,subprocess.CalledProcessError) as e: raise ReleaseError(f"Signature verification failed: {e}") from e

def rollback_plan(previous_tag: str, failed_tag: str, migrations: str) -> str:
    if not previous_tag or not failed_tag or previous_tag==failed_tag: raise ReleaseError("Rollback requires distinct tags.")
    actions={"none":"No database action required.","backward-compatible":"Keep schema; redeploy previous application artifact.","reversible":"Run reviewed down-migration only after backup and approval.","irreversible":"STOP: rollback may be unsafe; restore a tested backup or forward-fix."}
    if migrations not in actions: raise ReleaseError("Unknown database migration classification.")
    return "\n".join([f"# Rollback: {failed_tag} -> {previous_tag}","","1. Freeze deployments; preserve failed-release logs and evidence.",f"2. Verify immutable previous artifact and signature for {previous_tag}.","3. Confirm runtime configuration and external API compatibility.",f"4. Database: {migrations}. {actions[migrations]}","5. Deploy previous artifact using the approved platform procedure.","6. Run health, data-integrity, and critical-path smoke tests.","7. Record operator, time, digest, outcome, and incident follow-up.","8. Retain failed artifact; never overwrite release tags.",""])
