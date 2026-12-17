"""CLI entrypoint for executing practical use cases (`python -m use_cases`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from . import USE_CASE_REGISTRY, run_all_use_cases


def _format_human_summary(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("=" * 92)
    lines.append("Twin-Trajectory Memory Cache: Practical Use Cases")
    lines.append("=" * 92)
    for item in payload["use_cases"]:
        lines.append(f"\n[{item['slug']}] {item['title']}")
        lines.append(f"  {item['summary']}")
        lines.append("  Key Metrics:")
        for key, value in item["metrics"].items():
            lines.append(f"    - {key}: {value}")
    lines.append("\n" + "=" * 92)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    slugs = [slug for slug, _, _, _ in USE_CASE_REGISTRY]
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Run practical real-world use cases for twin-trajectory-memory-cache.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured RFC-8259 JSON output for all executed use cases.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic master seed (default: 42).",
    )
    parser.add_argument(
        "--only",
        choices=slugs,
        default=None,
        help="Run a single use case by slug.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    payload = run_all_use_cases(seed=args.seed, only=args.only)
    if args.json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(_format_human_summary(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
