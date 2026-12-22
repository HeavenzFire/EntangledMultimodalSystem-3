"""Fail-closed provenance gate for Sophia's MakeHuman-derived body assets."""
from __future__ import annotations
import hashlib
import re
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = "1.0"
CC0 = "CC0-1.0"
CC0_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
MAKEHUMAN_LICENSE_URL = "https://github.com/makehumancommunity/makehuman/blob/master/LICENSE.md"
MPFB_LICENSE_URL = "https://github.com/makehumancommunity/mpfb2/blob/master/LICENSE.md"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_KINDS = {"mesh", "texture", "rig", "morph", "pose", "material"}

class ProvenanceError(ValueError):
    """Raised when an asset manifest is incomplete, unsafe, or not CC0."""

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _contained_file(root: Path, relative: object, label: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ProvenanceError(f"{label} path must be a non-empty relative path")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ProvenanceError(f"{label} path must not be absolute or traverse parents")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise ProvenanceError(f"{label} resolves outside the asset root") from exc
    if not resolved.is_file():
        raise ProvenanceError(f"{label} file does not exist: {relative}")
    return resolved

def _verify_hash(path: Path, expected: object, label: str) -> str:
    if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
        raise ProvenanceError(f"{label} must declare a lowercase SHA-256 digest")
    actual = sha256_file(path)
    if actual != expected:
        raise ProvenanceError(f"{label} SHA-256 mismatch")
    return actual

def verify_manifest(manifest: Mapping[str, Any], asset_root: Path) -> dict[str, Any]:
    """Verify every referenced file; performs no network access or mesh rendering."""
    if not isinstance(manifest, Mapping):
        raise ProvenanceError("manifest must be a mapping")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ProvenanceError("unsupported manifest schema_version")
    if manifest.get("generator") != "MakeHuman":
        raise ProvenanceError("generator must be MakeHuman")
    version = manifest.get("generator_version")
    if not isinstance(version, str) or not version.strip():
        raise ProvenanceError("generator_version must identify the installed MakeHuman version")
    assets = manifest.get("source_assets")
    if not isinstance(assets, list) or not assets:
        raise ProvenanceError("source_assets must be a non-empty list")
    verified_assets, seen_ids = [], set()
    for index, asset in enumerate(assets):
        label = f"source_assets[{index}]"
        if not isinstance(asset, Mapping):
            raise ProvenanceError(f"{label} must be a mapping")
        asset_id = asset.get("asset_id")
        if not isinstance(asset_id, str) or not asset_id.strip() or asset_id in seen_ids:
            raise ProvenanceError(f"{label} asset_id must be non-empty and unique")
        seen_ids.add(asset_id)
        if asset.get("kind") not in _ALLOWED_KINDS:
            raise ProvenanceError(f"{label} has an unsupported asset kind")
        if asset.get("license") != CC0 or asset.get("license_url") != CC0_URL:
            raise ProvenanceError(f"{label} is not explicitly declared CC0-1.0")
        if asset.get("upstream_license_url") not in (MAKEHUMAN_LICENSE_URL, MPFB_LICENSE_URL):
            raise ProvenanceError(f"{label} must cite an official MakeHuman/MPFB license source")
        path = _contained_file(asset_root, asset.get("path"), label)
        verified_assets.append({"asset_id": asset_id, "kind": asset["kind"],
                                "sha256": _verify_hash(path, asset.get("sha256"), label)})
    output = manifest.get("output")
    if not isinstance(output, Mapping):
        raise ProvenanceError("output must be a mapping")
    output_path = _contained_file(asset_root, output.get("path"), "output")
    output_digest = _verify_hash(output_path, output.get("sha256"), "output")
    if output_path.suffix.lower() not in {".obj", ".dae", ".fbx", ".glb", ".gltf"}:
        raise ProvenanceError("output must be .obj, .dae, .fbx, .glb, or .gltf")
    return {"valid": True, "generator": "MakeHuman", "generator_version": version,
            "asset_count": len(verified_assets), "assets": verified_assets,
            "output_path": output.get("path"), "output_sha256": output_digest, "license": CC0}
