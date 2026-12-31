"""CLI for the frozen RealWorld 2016 zero-shot test."""

from __future__ import annotations

import argparse

from .realworld_eval import run_evaluation
from .realworld_preflight import run_preflight


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m har6.crossds.realworld",
        description=(
            "RealWorld 2016 preflight and one-shot zero-shot evaluation "
            "(protocol: har6/results/crossds/realworld/PROTOCOL.md)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "preflight",
        help=(
            "Check frozen artifacts, units, labels, window counts and "
            "per-activity channel statistics. Never invokes models."
        ),
    )
    evaluate = sub.add_parser(
        "evaluate",
        help=(
            "One-shot evaluation after preflight approval. Refuses to "
            "overwrite existing evaluation output."
        ),
    )
    evaluate.add_argument(
        "--approved",
        action="store_true",
        help="Required explicit approval after reviewing preflight.",
    )
    args = parser.parse_args(argv)
    if args.command == "preflight":
        return run_preflight()
    if args.command == "evaluate":
        return run_evaluation(approved=args.approved)
    parser.error("Unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
