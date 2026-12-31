"""Preprocessing diagnostics and sanity gate for Phase 1."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import config, data, utils
from .preprocess import (
    SHARED_ACTIVITIES,
    SHARED_LABELS,
    TRIM_SECONDS,
    WINDOW_STEP,
    MotionSenseWindows,
    load_motionsense,
)

MAGNITUDE_MIN_G = 0.75
MAGNITUDE_MAX_G = 1.25


def channel_statistics(X: np.ndarray) -> list[dict]:
    """Sample-level per-channel statistics for raw 6-channel windows."""
    X = np.asarray(X, dtype=np.float64)
    flat = X.reshape(-1, X.shape[-1])
    rows = []
    for i, name in enumerate(config.CHANNELS):
        values = flat[:, i]
        rows.append(
            {
                "channel": name,
                "mean": float(values.mean()),
                "std": float(values.std()),
                "min": float(values.min()),
                "max": float(values.max()),
                "median": float(np.median(values)),
            }
        )
    return rows


def activity_acc_statistics(
    X: np.ndarray, y: np.ndarray, dataset: str
) -> list[dict]:
    """Mean total acceleration per axis and magnitude per activity."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    rows = []
    for label in sorted(int(v) for v in np.unique(y)):
        mask = y == label
        acc = X[mask, :, :3]
        axis_mean = acc.mean(axis=(0, 1))
        magnitude = np.linalg.norm(acc, axis=-1)
        rows.append(
            {
                "dataset": dataset,
                "label": label,
                "activity": config.ACTIVITIES[label],
                "n_windows": int(mask.sum()),
                "n_samples": int(acc.shape[0] * acc.shape[1]),
                "mean_acc_x_g": float(axis_mean[0]),
                "mean_acc_y_g": float(axis_mean[1]),
                "mean_acc_z_g": float(axis_mean[2]),
                "mean_acc_magnitude_g": float(magnitude.mean()),
                "std_acc_magnitude_g": float(magnitude.std()),
            }
        )
    return rows


def build_report(motionsense: MotionSenseWindows, raw_uci: dict | None = None) -> dict:
    if raw_uci is None:
        raw_uci = data.load_raw()
    X_u = np.asarray(raw_uci["X_test"], dtype=np.float64)
    y_u = np.asarray(raw_uci["y_test"], dtype=np.int64)

    report = {
        "motionsense": {
            "source_dir": motionsense.source_dir,
            "n_recordings": int(motionsense.n_recordings),
            "n_windows": int(len(motionsense.y)),
            "n_subjects": int(len(np.unique(motionsense.subjects))),
            "window_length": int(motionsense.X_raw.shape[1]),
            "step": int(WINDOW_STEP),
            "trim_seconds": float(TRIM_SECONDS),
            "activity_order": list(SHARED_ACTIVITIES),
            "activity_labels": {name: label for name, label in zip(SHARED_ACTIVITIES, SHARED_LABELS)},
            "channel_statistics": channel_statistics(motionsense.X_raw),
            "activity_acc_statistics": activity_acc_statistics(
                motionsense.X_raw, motionsense.y, "motionsense"
            ),
        },
        "uci_test": {
            "n_windows": int(len(y_u)),
            "n_subjects": int(len(np.unique(raw_uci["subj_test"]))),
            "activity_order": list(config.ACTIVITIES),
            "channel_statistics": channel_statistics(X_u),
            "activity_acc_statistics": activity_acc_statistics(X_u, y_u, "uci_test"),
        },
        "gate": {},
    }

    mismatches = []
    if not np.all(np.isfinite(motionsense.X_raw)):
        mismatches.append("MotionSense contains non-finite values")
    if not np.all(np.isfinite(X_u)):
        mismatches.append("UCI contains non-finite values")
    for dataset_key in ("motionsense", "uci_test"):
        block = report[dataset_key]
        for row in block["activity_acc_statistics"]:
            mag = row["mean_acc_magnitude_g"]
            if not (MAGNITUDE_MIN_G <= mag <= MAGNITUDE_MAX_G):
                mismatches.append(
                    f"{dataset_key}/{row['activity']} mean acc magnitude "
                    f"{mag:.3f} g is outside "
                    f"[{MAGNITUDE_MIN_G:.2f}, {MAGNITUDE_MAX_G:.2f}] g"
                )
        acc = np.asarray(
            [
                r["mean_acc_magnitude_g"]
                for r in block["activity_acc_statistics"]
            ],
            dtype=np.float64,
        )
        report[dataset_key]["overall_mean_acc_magnitude_g"] = float(
            acc.mean()
        )

    report["gate"] = {
        "magnitude_min_g": MAGNITUDE_MIN_G,
        "magnitude_max_g": MAGNITUDE_MAX_G,
        "passed": len(mismatches) == 0,
        "mismatches": mismatches,
    }
    return report


def write_report(report: dict, out_dir: Path = config.RESULTS_DIR / "crossds") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    utils.write_json(out_dir / "preprocessing_report.json", report)

    lines = [
        "# MotionSense preprocessing diagnostics",
        "",
        "Raw (unscaled) windows after the specified preprocessing:",
        "3-sample median filter, causal 3rd-order Butterworth 20 Hz low-pass,",
        "2 s trimmed from each end, 128-sample windows step 64.",
        "",
        "## Dataset counts",
        "",
        f"* MotionSense: {report['motionsense']['n_recordings']} recordings, "
        f"{report['motionsense']['n_windows']} windows, "
        f"{report['motionsense']['n_subjects']} subjects",
        f"* UCI test: {report['uci_test']['n_windows']} windows, "
        f"{report['uci_test']['n_subjects']} subjects",
        "",
        "## Mean acceleration per axis and magnitude",
        "",
        "| dataset | activity | windows | mean x (g) | mean y (g) | mean z (g) | mean magnitude (g) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key in ("motionsense", "uci_test"):
        for row in report[key]["activity_acc_statistics"]:
            lines.append(
                f"| {key} | {row['activity']} | {row['n_windows']} | "
                f"{row['mean_acc_x_g']:+.4f} | {row['mean_acc_y_g']:+.4f} | "
                f"{row['mean_acc_z_g']:+.4f} | {row['mean_acc_magnitude_g']:.4f} |"
            )
    lines += [
        "",
        "## Per-channel statistics",
        "",
        "| dataset | channel | mean | std | min | max | median |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key in ("motionsense", "uci_test"):
        for row in report[key]["channel_statistics"]:
            lines.append(
                f"| {key} | {row['channel']} | {row['mean']:+.4f} | "
                f"{row['std']:.4f} | {row['min']:+.4f} | {row['max']:+.4f} | "
                f"{row['median']:+.4f} |"
            )
    gate = report["gate"]
    lines += [
        "",
        "## Gate",
        "",
        f"Magnitude range: [{gate['magnitude_min_g']:.2f}, "
        f"{gate['magnitude_max_g']:.2f}] g",
        f"Result: **{'PASS' if gate['passed'] else 'FAIL'}**",
    ]
    if gate["mismatches"]:
        lines += ["", "Mismatches:"] + [f"* {m}" for m in gate["mismatches"]]
    lines.append("")
    (out_dir / "preprocessing_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run_diagnostics(
    motionsense_dir: Path | str | None = None,
    out_dir: Path = config.RESULTS_DIR / "crossds",
) -> dict:
    motionsense = load_motionsense(motionsense_dir)
    report = build_report(motionsense)
    write_report(report, out_dir)
    return report
