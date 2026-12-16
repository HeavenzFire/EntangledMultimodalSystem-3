#!/usr/bin/env python3
"""Validate HeavenzFire UnifiedField discovery artifacts. Author: Zachary Dakota Hulse."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from unifiedfield_discovery import DiscoveryError, parse_llms_text, validate_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        for name in ("llms.txt", "llms-full.txt"):
            parsed = parse_llms_text((args.root / name).read_text(encoding="utf-8"))
            print(f"OK {name}: {len(parsed['links'])} safe links; untrusted={not parsed['trusted']}")
        manifest = json.loads((args.root / "discovery/manifest.json").read_text(encoding="utf-8"))
        validate_manifest(manifest)
        print("OK discovery/manifest.json: schema valid; execution_authority=false")
    except (OSError, json.JSONDecodeError, DiscoveryError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
