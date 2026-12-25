"""Byte-for-byte parity check for a limitations device run.

The Step 1 firmware change adds two timing arrays to the UART ``RES`` frame and
a seed field to ``INFO``.  It must not change a single logit, so this script
compares every ``device_logits_*.npy`` (and the derived predictions) of a new
run against the committed reference run for the same board and seed.

Usage:
    python -m har6.limitations.verify_seed_parity --board esp32 --seed 42
    python -m har6.limitations.verify_seed_parity --board esp32s3 --seed 42

Exit code 0 means every compared file is byte-identical, 1 means a mismatch or
a missing file.  A JSON report is written under ``har6/results/limitations/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .. import config

BOARDS = ("esp32", "esp32s3")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(reference: Path, candidate: Path) -> dict:
    """Compare one reference/candidate pair, byte for byte."""
    entry = {
        "name": reference.name,
        "reference": str(reference),
        "candidate": str(candidate),
    }
    if not candidate.exists():
        entry.update(status="MISSING", reference_sha256=sha256(reference))
        return entry
    reference_bytes = reference.read_bytes()
    candidate_bytes = candidate.read_bytes()
    entry.update(
        status="MATCH" if reference_bytes == candidate_bytes else "MISMATCH",
        reference_sha256=hashlib.sha256(reference_bytes).hexdigest(),
        candidate_sha256=hashlib.sha256(candidate_bytes).hexdigest(),
        reference_bytes=len(reference_bytes),
        candidate_bytes=len(candidate_bytes),
    )
    return entry


def verify(board: str, seed: int, run: Path, reference: Path) -> dict:
    prefixes = ("device_logits_", "device_predictions_")
    entries = []
    for prefix in prefixes:
        for ref_path in sorted((reference / "raw").glob(f"{prefix}*.npy")):
            entries.append(
                compare(ref_path, run / "raw" / ref_path.name)
            )
    if not entries:
        raise SystemExit(
            f"no device_logits_/device_predictions_ files under {reference / 'raw'}"
        )

    statuses = {entry["status"] for entry in entries}
    passed = statuses == {"MATCH"}
    return {
        "board": board,
        "seed": seed,
        "run": str(run),
        "reference": str(reference),
        "passed": passed,
        "counts": {
            status: sum(1 for e in entries if e["status"] == status)
            for status in sorted(statuses)
        },
        "entries": entries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True, choices=BOARDS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--run",
        type=Path,
        default=None,
        help="new run directory (default: device_results/limitations/seed<N>/<board>)",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="reference run directory (default: device_results/<board>)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    run = args.run or (
        config.PROJECT_ROOT
        / "device_results"
        / "limitations"
        / f"seed{args.seed}"
        / args.board
    )
    reference = args.reference or (
        config.PROJECT_ROOT / "device_results" / args.board
    )
    report = verify(args.board, args.seed, run, reference)

    out = args.out or (
        config.RESULTS_DIR / "limitations" / f"seed{args.seed}_parity_{args.board}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for entry in report["entries"]:
        print(f"{entry['status']:8s} {entry['name']}")
    print(
        f"{'PASS' if report['passed'] else 'FAIL'} {args.board} seed {args.seed}: "
        f"{report['counts']} -> {out}"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
