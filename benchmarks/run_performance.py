"""Reproducible local smoke benchmark; emits JSON to stdout or --output."""
import argparse
import hashlib
import json
from pathlib import Path

from src.entangled_multimodal_system.performance import benchmark_callable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    payload = b"heavenzfire-performance-baseline" * 2048
    expected = hashlib.sha256(payload).hexdigest()
    result = benchmark_callable(
        lambda: hashlib.sha256(payload).hexdigest(),
        warmups=args.warmups,
        iterations=args.iterations,
        validator=lambda digest: digest == expected,
    )
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
