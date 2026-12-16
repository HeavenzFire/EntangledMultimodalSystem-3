#!/usr/bin/env python3
"""Sign a UnifiedField discovery manifest with an external Ed25519 key. Author: Zachary Dakota Hulse."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from unifiedfield_discovery import DiscoveryError, sign_manifest_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--private-key", type=Path, required=True)
    parser.add_argument("--signature", type=Path, required=True)
    parser.add_argument("--key-id", required=True)
    args = parser.parse_args()
    try:
        result = sign_manifest_file(args.manifest, args.private_key, args.signature, args.key_id)
    except (OSError, DiscoveryError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"Signed manifest with {result['algorithm']} key id {result['public_key_id']}; private key not copied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
