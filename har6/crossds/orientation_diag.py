"""Orientation diagnostic, chosen after seeing Phase 1.

This is a post-hoc diagnostic, not a protocol change: rotate MotionSense
total_acc and body_gyro with x'=-y, y'=x, z'=z, apply the frozen Phase 1 UCI
training scalers, and evaluate the existing 100 TFLite models.

Dataset mounting correction: UCI-HAR is waist-mounted; MotionSense is front
trouser pocket.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, data, metrics as har_metrics, utils
from . import evaluate as phase1_eval
from .metrics5 import per_subject_metrics, shared_classification_metrics
from .preprocess import (
    LAYING_INDEX,
    SHARED_ACTIVITIES,
    load_frozen_scalers,
    load_motionsense,
)

DIAG_DIR = config.RESULTS_DIR / "crossds" / "orientation_diagnostic"
RUNS_OUT_DIR = DIAG_DIR / "runs"
PREDICTIONS_OUT_DIR = DIAG_DIR / "predictions"
PHASE1_DIR = config.RESULTS_DIR / "crossds"
NOTE = (
    "orientation diagnostic, chosen after seeing Phase 1; "
    "post-hoc rotation x'=-y, y'=x, z'=z applied to MotionSense acc and gyro "
    "before the frozen UCI scalers; UCI-HAR is waist-mounted, MotionSense is "
    "front trouser pocket"
)
DATASET = "motionsense_rotated"
VARIANT_LABEL = "phase1_models_rotated_motionsense"


def rotate_motionsense(X_raw: np.ndarray) -> np.ndarray:
    """Rotate both 3-axis blocks: x' = -y, y' = x, z' = z."""
    X = np.asarray(X_raw, dtype=np.float32)
    if X.ndim != 3 or X.shape[-1] != 6:
        raise ValueError(f"Expected (n, 128, 6), got {X.shape}")
    out = np.empty_like(X)
    out[..., 0] = -X[..., 1]
    out[..., 1] = X[..., 0]
    out[..., 2] = X[..., 2]
    out[..., 3] = -X[..., 4]
    out[..., 4] = X[..., 3]
    out[..., 5] = X[..., 5]
    return out


def _pred_path(variant: str, model: str, seed: int, precision: str) -> Path:
    return (
        PREDICTIONS_OUT_DIR
        / variant
        / model
        / f"seed{seed}"
        / f"{precision}.npy"
    )


def _run_path(variant: str, model: str, seed: int, precision: str) -> Path:
    return (
        RUNS_OUT_DIR / variant / model / f"seed{seed}" / f"{precision}.json"
    )


def evaluate_rotated(
    force: bool = False, chunk_size: int = 2048
) -> None:
    ms = load_motionsense()
    scalers = load_frozen_scalers()
    X_rot_raw = rotate_motionsense(ms.X_raw)
    X_signal = scalers.transform_signal(X_rot_raw)
    S_stats = scalers.transform_stats(X_rot_raw)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    # Save rotation / scaling sanity checks without touching Phase 1 outputs.
    raw_uci = data.load_raw()
    X_uci = np.asarray(raw_uci["X_test"], dtype=np.float64)
    rotate_check = {
        "note": NOTE,
        "rotation": {"x_prime": "-y", "y_prime": "x", "z_prime": "z",
                     "applied_to": "both total_acc and body_gyro"},
        "dataset_mounting": {
            "uci_har": "waist-mounted",
            "motionsense": "front trouser pocket",
        },
        "original_motionsense_channel_means": {
            name: float(ms.X_raw[..., i].mean())
            for i, name in enumerate(config.CHANNELS)
        },
        "rotated_motionsense_channel_means": {
            name: float(X_rot_raw[..., i].mean())
            for i, name in enumerate(config.CHANNELS)
        },
        "uci_test_channel_means": {
            name: float(X_uci[..., i].mean())
            for i, name in enumerate(config.CHANNELS)
        },
        "mean_acc_magnitude_original_g": float(
            np.linalg.norm(ms.X_raw[..., :3], axis=-1).mean()
        ),
        "mean_acc_magnitude_rotated_g": float(
            np.linalg.norm(X_rot_raw[..., :3], axis=-1).mean()
        ),
        "n_windows": int(len(ms.y)),
        "n_subjects": int(len(np.unique(ms.subjects))),
    }
    utils.write_json(DIAG_DIR / "rotation_check.json", rotate_check)

    for variant in config.VARIANTS:
        S_arg = S_stats if variant == "improved" else None
        for model in config.MODEL_NAMES:
            for seed in config.SEEDS:
                for precision in ("float32", "int8"):
                    json_path = _run_path(variant, model, seed, precision)
                    pred_path = _pred_path(variant, model, seed, precision)
                    if (
                        not force
                        and json_path.exists()
                        and pred_path.exists()
                    ):
                        continue
                    tflite_path = (
                        config.RUNS_DIR
                        / variant
                        / model
                        / f"seed{seed}"
                        / f"{precision}.tflite"
                    )
                    blob = tflite_path.read_bytes()
                    probs = phase1_eval.predict_chunks(
                        blob, X_signal, S_arg, chunk_size=chunk_size
                    )
                    preds = probs.argmax(axis=1).astype(np.int16)
                    metric = shared_classification_metrics(ms.y, preds)
                    ps = per_subject_metrics(ms.y, preds, ms.subjects)
                    record = {
                        "dataset": DATASET,
                        "variant": variant,
                        "model": model,
                        "seed": int(seed),
                        "precision": precision,
                        "note": NOTE,
                        "source_model": str(
                            tflite_path.relative_to(config.PROJECT_ROOT)
                        ),
                        "metrics": metric,
                        "per_subject": ps,
                    }
                    json_path.parent.mkdir(parents=True, exist_ok=True)
                    pred_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(pred_path, preds)
                    utils.write_json(json_path, record)
                    print(
                        f"{variant:8s} {model:12s} seed{seed} {precision:7s} "
                        f"acc={metric['accuracy']:.4f} "
                        f"macroF1={metric['macro_f1']:.4f} "
                        f"S/St={metric['static_macro_f1']:.4f} "
                        f"lay={metric['laying_pred_count']} "
                        f"({100*metric['laying_pred_rate']:.2f}%)"
                    )


def aggregate(force: bool = False) -> None:
    records = []
    for path in sorted(RUNS_OUT_DIR.rglob("*.json")):
        rec = utils.read_json(path)
        if rec and "metrics" in rec:
            records.append(rec)
    if not records:
        raise RuntimeError(f"No diagnostic records under {RUNS_OUT_DIR}")
    rows = [phase1_eval._metric_row(r) for r in records]
    df = pd.DataFrame(rows)
    df["_variant_order"] = df["variant"].map(phase1_eval._cell_order)
    df["_model_order"] = df["model"].map(phase1_eval._model_order)
    df["_precision_order"] = df["precision"].map(phase1_eval._precision_order)
    df = df.sort_values(
        ["_variant_order", "_precision_order", "_model_order", "seed"]
    ).drop(columns=["_variant_order", "_model_order", "_precision_order"])
    df.to_csv(DIAG_DIR / "per_run.csv", index=False)

    metric_cols = phase1_eval._summary_metrics(list(df.columns))
    summary = phase1_eval._aggregate_summary(df, metric_cols)
    summary.to_csv(DIAG_DIR / "summary.csv", index=False)

    ps_detail, ps_summary = phase1_eval._aggregate_per_subject(records)
    ps_detail.to_csv(DIAG_DIR / "per_subject.csv", index=False)
    ps_summary.to_csv(DIAG_DIR / "per_subject_summary.csv", index=False)
    phase1_eval._write_per_subject_markdown(
        ps_summary, DIAG_DIR / "per_subject_scores.md"
    )

    cm_per_run, cm_agg = phase1_eval._confusion_matrices(records)
    utils.write_json(DIAG_DIR / "confusion_matrices.json", cm_per_run)
    utils.write_json(DIAG_DIR / "confusion_matrices_aggregate.json", cm_agg)
    phase1_eval._write_confusion_markdown(
        cm_agg, DIAG_DIR / "confusion_matrices.md"
    )

    lay_cols = ["dataset", "variant", "model", "precision", "seed"]
    lay_metrics = [
        "n_windows",
        "laying_pred_count",
        "laying_pred_rate",
    ] + [f"lay_from_{a.lower()}" for a in SHARED_ACTIVITIES]
    lay_detail = df[lay_cols + [c for c in lay_metrics if c in df.columns]].copy()
    lay_detail.to_csv(DIAG_DIR / "laying_predictions_detail.csv", index=False)
    lay_rows = []
    for keys, group in lay_detail.groupby(
        ["variant", "model", "precision"], sort=False
    ):
        row = dict(zip(["variant", "model", "precision"], keys))
        for metric in lay_metrics[1:]:
            if metric in group.columns:
                stats = har_metrics.summary_stats(group[metric].values)
                row[f"{metric}_mean"] = stats["mean"]
                row[f"{metric}_std"] = stats["std"]
        lay_rows.append(row)
    pd.DataFrame(lay_rows).to_csv(DIAG_DIR / "laying_predictions.csv", index=False)

    # Compare with Phase 1 unrotated MotionSense.
    phase1_per_run = pd.read_csv(PHASE1_DIR / "per_run.csv")
    p1 = phase1_per_run[phase1_per_run["dataset"] == "motionsense"].copy()
    compare_metrics = [
        "accuracy",
        "macro_f1",
        "static_macro_f1",
        "sitting_f1",
        "standing_f1",
        "laying_pred_rate",
    ] + [f"f1_{a.lower()}" for a in SHARED_ACTIVITIES]
    comp_rows = []
    keys = ["variant", "model", "precision"]
    for key, group in df.groupby(keys, sort=False):
        variant, model, precision = key
        base = p1[
            (p1["variant"] == variant)
            & (p1["model"] == model)
            & (p1["precision"] == precision)
        ]
        if not len(base):
            continue
        base = base.sort_values("seed")
        rot = group.sort_values("seed")
        for metric in compare_metrics:
            b_stats = har_metrics.summary_stats(base[metric].values)
            r_stats = har_metrics.summary_stats(rot[metric].values)
            paired = (
                rot.set_index("seed")[metric] - base.set_index("seed")[metric]
            ).dropna()
            comp_rows.append(
                {
                    "variant": variant,
                    "model": model,
                    "precision": precision,
                    "metric": metric,
                    "phase1_mean": b_stats["mean"],
                    "phase1_std": b_stats["std"],
                    "orientation_mean": r_stats["mean"],
                    "orientation_std": r_stats["std"],
                    "delta_orientation_minus_phase1_mean": r_stats["mean"]
                    - b_stats["mean"],
                    "delta_seed_mean": float(paired.mean()),
                    "delta_seed_std": float(paired.std(ddof=1)),
                    "seeds_higher": int((paired > 0).sum()),
                    "seeds_lower": int((paired < 0).sum()),
                }
            )
    comp = pd.DataFrame(comp_rows)
    if len(comp):
        comp["_variant_order"] = comp["variant"].map(phase1_eval._cell_order)
        comp["_precision_order"] = comp["precision"].map(
            phase1_eval._precision_order
        )
        comp["_model_order"] = comp["model"].map(phase1_eval._model_order)
        comp = comp.sort_values(
            ["_variant_order", "_precision_order", "_model_order", "metric"]
        ).drop(columns=["_variant_order", "_precision_order", "_model_order"])
    comp.to_csv(DIAG_DIR / "orientation_vs_phase1.csv", index=False)

    _write_summary_md(summary, comp, rotate_check=None)
    print(f"Wrote orientation diagnostic artifacts under {DIAG_DIR}")


def _write_summary_md(
    summary: pd.DataFrame, comp: pd.DataFrame, rotate_check: dict | None
) -> None:
    fmt = phase1_eval._fmt_ms
    if rotate_check is None:
        rotate_check = utils.read_json(DIAG_DIR / "rotation_check.json", {})
    lines = [
        "# HAR6 orientation diagnostic, chosen after seeing Phase 1",
        "",
        "**This is a post-hoc diagnostic, not a protocol change.** The rotation",
        "`x' = -y, y' = x, z' = z` was chosen after Phase 1 results were seen.",
        "It applies the same rotation to both MotionSense total acceleration and",
        "body gyro before applying the frozen Phase 1 UCI training scalers.",
        "No retraining and no existing Phase 1 artifacts were modified.",
        "",
        "**Dataset mounting correction:** UCI-HAR is waist-mounted; MotionSense",
        "is front trouser pocket. (This corrects the earlier Phase 1 narrative",
        "that described the orientation difference as a generic phone-in-pocket",
        "offset.)",
        "",
        "All metrics are mean ± SD over seeds 42-46. MotionSense uses the five",
        "shared classes; predicted LAYING is an error and all six model outputs",
        "remain unmasked.",
        "",
    ]
    rc = rotate_check or {}
    lines += [
        "## Rotation check",
        "",
        "Channel means before rotation, after rotation, and on UCI test:",
        "",
        "| channel | MotionSense original | MotionSense rotated | UCI test |",
        "|---|---:|---:|---:|",
    ]
    for ch in config.CHANNELS:
        lines.append(
            f"| {ch} | "
            f"{rc.get('original_motionsense_channel_means', {}).get(ch, float('nan')):+.4f} | "
            f"{rc.get('rotated_motionsense_channel_means', {}).get(ch, float('nan')):+.4f} | "
            f"{rc.get('uci_test_channel_means', {}).get(ch, float('nan')):+.4f} |"
        )
    lines += [
        "",
        f"Mean acceleration magnitude: original "
        f"{rc.get('mean_acc_magnitude_original_g', float('nan')):.4f} g, "
        f"rotated {rc.get('mean_acc_magnitude_rotated_g', float('nan')):.4f} g.",
        "",
    ]

    for precision in ("float32", "int8"):
        lines += [
            f"## Rotated MotionSense — {precision}",
            "",
            "| variant | model | accuracy | 5-class macro F1 | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING pred rate |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        sub = summary[summary["precision"] == precision]
        for _, row in sub.iterrows():
            lines.append(
                f"| {row['variant']} | {row['model']} | "
                f"{fmt(row['accuracy_mean'], row['accuracy_std'])} | "
                f"{fmt(row['macro_f1_mean'], row['macro_f1_std'])} | "
                f"{fmt(row['static_macro_f1_mean'], row['static_macro_f1_std'])} | "
                f"{fmt(row['sitting_f1_mean'], row['sitting_f1_std'])} | "
                f"{fmt(row['standing_f1_mean'], row['standing_f1_std'])} | "
                f"{fmt(100*row['laying_pred_rate_mean'], 100*row['laying_pred_rate_std'], 2)}% |"
            )
        lines.append("")

    lines += [
        "## Comparison with Phase 1 (unrotated MotionSense)",
        "",
        "`delta` = rotated minus Phase 1 unrotated, mean over seeds 42-46.",
        "",
        "| variant | model | precision | metric | Phase 1 | Rotated | delta | seeds higher/lower |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    picked = comp[
        comp["metric"].isin(
            [
                "accuracy",
                "macro_f1",
                "static_macro_f1",
                "sitting_f1",
                "standing_f1",
                "laying_pred_rate",
            ]
        )
    ]
    for _, row in picked.iterrows():
        lines.append(
            f"| {row['variant']} | {row['model']} | {row['precision']} | "
            f"{row['metric']} | "
            f"{fmt(row['phase1_mean'], row['phase1_std'])} | "
            f"{fmt(row['orientation_mean'], row['orientation_std'])} | "
            f"{row['delta_orientation_minus_phase1_mean']:+.4f} | "
            f"{int(row['seeds_higher'])}/{int(row['seeds_lower'])} |"
        )
    lines += [
        "",
        "## Artifacts",
        "",
        "* `rotation_check.json` — rotation and channel-mean sanity check.",
        "* `orientation_vs_phase1.csv` — full metric comparison including per-class F1.",
        "* `per_run.csv`, `summary.csv` — per-run and seed summaries.",
        "* `per_subject.csv`, `per_subject_summary.csv`, `per_subject_scores.md`.",
        "* `laying_predictions.csv`, `laying_predictions_detail.csv`.",
        "* `confusion_matrices.json`, `confusion_matrices_aggregate.json`, "
        "`confusion_matrices.md`.",
        "* `runs/`, `predictions/` — per-run JSON and MotionSense predictions.",
        "",
        "Label: **orientation diagnostic, chosen after seeing Phase 1**.",
        "",
    ]
    (DIAG_DIR / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m har6.crossds.orientation_diag",
        description="Post-hoc orientation diagnostic on existing HAR6 models.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument(
        "command", choices=["evaluate", "aggregate", "all"], nargs="?", default="all"
    )
    args = parser.parse_args(argv)
    if args.command in ("evaluate", "all"):
        evaluate_rotated(force=args.force, chunk_size=args.chunk_size)
    if args.command in ("aggregate", "all"):
        aggregate(force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
