"""CLI for HAR6 cross-dataset evaluation (laptop only, additive artifacts)."""

from __future__ import annotations

import argparse
from pathlib import Path

from .diagnostics import run_diagnostics
from .evaluate import aggregate_results, evaluate_all, run_phase1
from .preprocess import DEFAULT_MOTIONSENSE_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m har6.crossds.cli",
        description="UCI-HAR -> MotionSense cross-dataset evaluation (HAR6).",
    )
    parser.add_argument(
        "--motionsense-dir",
        type=Path,
        default=DEFAULT_MOTIONSENSE_DIR,
        help="Path to MotionSense A_DeviceMotion_data (outer or inner folder).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute evaluations even if per-run JSON already exists.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1024,
        help="Number of windows per TFLite inference batch.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "diagnostics",
        help="Preprocess MotionSense, write diagnostics, run the magnitude gate.",
    )
    sub.add_parser(
        "evaluate",
        help="Evaluate existing models on MotionSense and UCI5 (no retraining).",
    )
    sub.add_parser(
        "aggregate",
        help="Rebuild summary/per-subject/confusion artifacts from run JSON.",
    )
    sub.add_parser(
        "phase1",
        help="Diagnostics gate, then evaluate + aggregate.",
    )
    args = parser.parse_args(argv)

    if args.command == "diagnostics":
        report = run_diagnostics(args.motionsense_dir)
        print(
            "Preprocessing gate:",
            "PASS" if report["gate"]["passed"] else "FAIL",
        )
        for key in ("motionsense", "uci_test"):
            print(
                f"  {key} overall mean acc magnitude: "
                f"{report[key]['overall_mean_acc_magnitude_g']:.4f} g"
            )
        if not report["gate"]["passed"]:
            for m in report["gate"]["mismatches"]:
                print(" -", m)
            return 2
        return 0
    if args.command == "evaluate":
        evaluate_all(
            motionsense_dir=args.motionsense_dir,
            chunk_size=args.chunk_size,
            force=args.force,
        )
        aggregate_results()
        return 0
    if args.command == "aggregate":
        aggregate_results()
        return 0
    if args.command == "phase1":
        run_phase1(
            motionsense_dir=args.motionsense_dir,
            chunk_size=args.chunk_size,
            force=args.force,
        )
        return 0
    parser.error(f"Unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
