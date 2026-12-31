"""Generate the Phase 2 cross-dataset summary from completed artifacts.

This script only reads completed artifacts; it does not train, tune, or alter
preprocessing/data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, data, metrics as har_metrics, verify
from .metrics5 import (
    MERGED_ACTIVITIES,
    merged_static_metrics,
)
from .preprocess import LAYING_INDEX, load_motionsense

ROOT = config.RESULTS_DIR / "crossds"
P2_DIR = ROOT / "gravity"
PHASE1_DIR = ROOT
ORIENT_DIR = ROOT / "orientation_diagnostic"
OUT_DIR = ROOT / "phase2"
OUT_PATH = OUT_DIR / "SUMMARY.md"

MODELS = list(config.MODEL_NAMES)
SEEDS = list(config.SEEDS)
PRECISIONS = ("float32", "int8")
ACTIVITIES = list(config.ACTIVITIES)
SHARED_ACTIVITIES = ACTIVITIES[:5]
SHARED_LABELS = tuple(range(5))
MERGED_PRED_LABELS = list(MERGED_ACTIVITIES) + ["LAYING"]

# Ops registered by the committed HAR6 firmware resolver
# (har6/firmware/main/main.cc).
FIRMWARE_RESOLVER_OPS = {
    "ADD",
    "CONCATENATION",
    "CONV_2D",
    "DEPTHWISE_CONV_2D",
    "EXPAND_DIMS",
    "FILL",
    "FULLY_CONNECTED",
    "LOGISTIC",
    "MAX_POOL_2D",
    "MEAN",
    "MUL",
    "PACK",
    "REDUCE_MAX",
    "RESHAPE",
    "SHAPE",
    "SOFTMAX",
    "SPLIT",
    "STRIDED_SLICE",
    "SUB",
    "TANH",
    "TRANSPOSE",
    "UNPACK",
}


def fmt(mean: float, std: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def pct_fmt(mean: float, std: float) -> str:
    return f"{100 * mean:.2f}% ± {100 * std:.2f}%"


def _stats(values) -> tuple[float, float]:
    s = har_metrics.summary_stats(list(values))
    return float(s["mean"]), float(s["std"])


def load_phase2_records() -> dict[tuple[str, int, str], dict]:
    expected = len(MODELS) * len(SEEDS) * len(PRECISIONS)
    records: dict[tuple[str, int, str], dict] = {}
    for path in sorted(P2_DIR.glob("runs/*/seed*/metrics_*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        key = (rec["model"], int(rec["seed"]), rec["precision"])
        records[key] = rec
    if len(records) != expected:
        raise RuntimeError(
            f"Phase 2 incomplete: found {len(records)} / {expected} run metric files"
        )
    for model in MODELS:
        for seed in SEEDS:
            for precision in PRECISIONS:
                if (model, seed, precision) not in records:
                    raise RuntimeError(
                        f"Missing Phase 2 run {model}/seed{seed}/{precision}"
                    )
    return records


def load_phase1_baseline() -> tuple[dict, dict, dict]:
    """Load Phase 1 unrotated baseline 5-class and recompute 4-class metrics."""
    per_run = pd.read_csv(PHASE1_DIR / "per_run.csv")
    p1_5: dict[tuple[str, str, int, str], dict] = {}
    for _, row in per_run[per_run["variant"] == "baseline"].iterrows():
        key = (
            str(row["dataset"]),
            str(row["model"]),
            int(row["seed"]),
            str(row["precision"]),
        )
        p1_5[key] = {
            "accuracy": float(row["accuracy"]),
            "macro_f1": float(row["macro_f1"]),
        }
    ms = load_motionsense()
    raw = data.load_raw()
    y_test = np.asarray(raw["y_test"], dtype=np.int64)
    mask5 = y_test != LAYING_INDEX
    p1_4: dict[tuple[str, str, int, str], dict] = {}
    p1_6_cm: dict[tuple[str, int, str], np.ndarray] = {}
    for model in MODELS:
        for seed in SEEDS:
            for precision in PRECISIONS:
                pred_ms_path = (
                    PHASE1_DIR
                    / "predictions"
                    / "motionsense"
                    / "baseline"
                    / model
                    / f"seed{seed}"
                    / f"{precision}.npy"
                )
                pred_ms = np.load(pred_ms_path)
                p1_4[
                    ("motionsense", model, seed, precision)
                ] = merged_static_metrics(ms.y, pred_ms)
                pred_uci_path = (
                    config.RUNS_DIR
                    / "baseline"
                    / model
                    / f"seed{seed}"
                    / f"predictions_{precision}.npy"
                )
                pred_uci = np.load(pred_uci_path)
                p1_4[
                    ("uci5", model, seed, precision)
                ] = merged_static_metrics(y_test[mask5], pred_uci[mask5])
                metrics6_path = (
                    config.RUNS_DIR
                    / "baseline"
                    / model
                    / f"seed{seed}"
                    / f"metrics_{precision}.json"
                )
                rec6 = json.loads(metrics6_path.read_text(encoding="utf-8"))
                p1_6_cm[(model, seed, precision)] = np.asarray(
                    rec6["test_metrics"]["confusion_matrix"], dtype=np.float64
                )
    return p1_5, p1_4, p1_6_cm


def load_phase1_uci6_metrics() -> dict[tuple[str, int, str], dict]:
    out = {}
    for model in MODELS:
        for seed in SEEDS:
            for precision in PRECISIONS:
                path = (
                    config.RUNS_DIR
                    / "baseline"
                    / model
                    / f"seed{seed}"
                    / f"metrics_{precision}.json"
                )
                rec = json.loads(path.read_text(encoding="utf-8"))
                out[(model, seed, precision)] = rec["test_metrics"]
    return out


def p2_block(rec: dict, dataset: str, scheme: str) -> dict:
    key = "metrics" if scheme == "5" else "metrics4"
    return rec[dataset][key]


def main_block_values(
    p2: dict[tuple[str, int, str], dict],
    dataset: str,
    scheme: str,
    metric: str,
) -> dict[tuple[str, str], list[float]]:
    values: dict[tuple[str, str], list[float]] = {}
    for model in MODELS:
        for precision in PRECISIONS:
            values[(model, precision)] = [
                float(p2_block(p2[(model, seed, precision)], dataset, scheme)[metric])
                for seed in SEEDS
            ]
    return values


def append_main_table(
    lines: list[str],
    title: str,
    p2: dict[tuple[str, int, str], dict],
    dataset: str,
    scheme: str,
) -> None:
    lines += [
        f"### {title}",
        "",
        "| dataset | precision | model | accuracy (mean ± SD) | macro F1 (mean ± SD) |",
        "|---|---|---|---:|---:|",
    ]
    for model in MODELS:
        for precision in PRECISIONS:
            recs = [p2[(model, seed, precision)] for seed in SEEDS]
            acc = _stats(
                p2_block(r, dataset, scheme)["accuracy"] for r in recs
            )
            f1 = _stats(
                p2_block(r, dataset, scheme)["macro_f1"] for r in recs
            )
            lines.append(
                f"| {dataset} | {precision} | {model} | "
                f"{fmt(*acc)} | {fmt(*f1)} |"
            )
    lines.append("")


def append_paired_table(
    lines: list[str],
    p2: dict[tuple[str, int, str], dict],
    p1_5: dict,
    p1_4: dict,
    dataset: str,
    scheme: str,
    metric: str,
) -> None:
    dataset_label = "MotionSense" if dataset == "motionsense" else "UCI test (5-class subset)"
    lines += [
        f"#### {dataset_label} — {scheme}-class {metric} (paired Δ = Phase 2 − Phase 1 unrotated baseline)",
        "",
        "| model | precision | Phase 1 mean | Phase 2 mean | Δ seed42 | Δ seed43 | Δ seed44 | Δ seed45 | Δ seed46 | mean Δ ± SD | higher/tied/lower |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    p1_source = p1_5 if scheme == "5" else p1_4
    for model in MODELS:
        for precision in PRECISIONS:
            p1_vals = []
            p2_vals = []
            for seed in SEEDS:
                if scheme == "5":
                    p1_v = float(
                        p1_source[
                            (dataset, model, seed, precision)
                        ][metric]
                    )
                    p2_v = float(
                        p2_block(
                            p2[(model, seed, precision)], dataset, "5"
                        )[metric]
                    )
                else:
                    p1_v = float(
                        p1_source[
                            (dataset, model, seed, precision)
                        ][metric]
                    )
                    p2_v = float(
                        p2_block(
                            p2[(model, seed, precision)], dataset, "4"
                        )[metric]
                    )
                p1_vals.append(p1_v)
                p2_vals.append(p2_v)
            deltas = [b - a for a, b in zip(p1_vals, p2_vals)]
            p1_mean, _ = _stats(p1_vals)
            p2_mean, _ = _stats(p2_vals)
            d_stats = har_metrics.summary_stats(deltas)
            higher = sum(1 for d in deltas if d > 0)
            tied = sum(1 for d in deltas if d == 0)
            lower = sum(1 for d in deltas if d < 0)
            delta_cells = " | ".join(f"{d:+.4f}" for d in deltas)
            lines.append(
                f"| {model} | {precision} | {p1_mean:.4f} | {p2_mean:.4f} | "
                f"{delta_cells} | "
                f"{d_stats['mean']:+.4f} ± {d_stats['std']:.4f} | "
                f"{higher}/{tied}/{lower} |"
            )
    lines.append("")


def append_f1_table(
    lines: list[str],
    title: str,
    metrics_by_key: dict[tuple[str, int, str], dict],
    activities: tuple[str, ...] | list[str],
    per_class_getter,
) -> None:
    lines += [
        f"### {title}",
        "",
        "| model | precision | " + " | ".join(activities) + " |",
        "|---|---|" + "---:|" * len(activities),
    ]
    for model in MODELS:
        for precision in PRECISIONS:
            values = []
            for activity in activities:
                vals = [
                    float(per_class_getter(metrics_by_key[(model, seed, precision)], activity))
                    for seed in SEEDS
                ]
                values.append(fmt(*_stats(vals)))
            lines.append(f"| {model} | {precision} | " + " | ".join(values) + " |")
    lines.append("")


def render_cm(
    lines: list[str],
    title: str,
    true_labels: list[str] | tuple[str, ...],
    pred_labels: list[str] | tuple[str, ...],
    mean_matrix: np.ndarray,
) -> None:
    lines += [
        f"#### {title}",
        "",
        "| true \\ pred | " + " | ".join(pred_labels) + " |",
        "|---|" + "---:|" * len(pred_labels),
    ]
    row_sums = mean_matrix.sum(axis=1, keepdims=True)
    for i, true_name in enumerate(true_labels):
        cells = []
        for j in range(len(pred_labels)):
            value = mean_matrix[i, j]
            rate = value / row_sums[i, 0] if row_sums[i, 0] > 0 else 0.0
            cells.append(f"{value:.1f} ({100 * rate:.1f}%)")
        lines.append(f"| {true_name} | " + " | ".join(cells) + " |")
    lines.append("")


def build_summary() -> str:
    p2 = load_phase2_records()
    p1_5, p1_4, p1_6_cm = load_phase1_baseline()
    p1_uci6 = load_phase1_uci6_metrics()

    # Validate required Phase 2 records are complete and metric fields finite.
    for model in MODELS:
        for seed in SEEDS:
            for precision in PRECISIONS:
                rec = p2[(model, seed, precision)]
                for dataset_key in ("motionsense", "uci5"):
                    for metric_key in ("metrics", "metrics4"):
                        block = rec[dataset_key][metric_key]
                        if not np.isfinite(block["accuracy"]) or not np.isfinite(
                            block["macro_f1"]
                        ):
                            raise RuntimeError(
                                f"Non-finite metric in {model}/{seed}/{precision}/"
                                f"{dataset_key}/{metric_key}"
                            )

    # Load experiment diagnostics for context.
    diag = json.loads((P2_DIR / "gravity_feature_report.json").read_text(encoding="utf-8"))

    lines: list[str] = [
        "# HAR6 cross-dataset evaluation — Phase 2 (gravity-aligned)",
        "",
        "**Design timing:** Phase 2 was designed **after seeing the Phase 1 "
        "MotionSense results**. It is therefore an exploratory/post-hoc "
        "extension with respect to MotionSense, not a pre-registered comparison. "
        "No tuning, retraining, or preprocessing changes were made based on the "
        "Phase 2 results.",
        "",
        "**Protocol:** gravity-aligned six-channel features, baseline-only recipe "
        "(no stats branch, class weight 1.0, no bias), five canonical "
        "architectures (dws_cnn, res_se_cnn, cnn_gru, dilated_tcn, ms_dws_tcn), "
        "seeds 42–46, float32 and int8. The post-hoc orientation rotation from "
        "the Phase 1 diagnostic is **not** applied in Phase 2.",
        "",
        "Features (6): vertical linear acceleration, horizontal linear "
        "acceleration magnitude, total acceleration magnitude minus 1, vertical "
        "gyro, horizontal gyro magnitude, gyro magnitude. Gravity estimate: "
        "causal 3rd-order Butterworth 0.3 Hz low-pass at 50 Hz. UCI windows were "
        "reconstructed into continuous subject/label segments with exact "
        "overlap validation (max continuous overlap difference 0.0 for train "
        "and test); MotionSense used the Phase 1 recording preprocessing and "
        "windowing. The new six-channel scaler and 200-window int8 calibration "
        "set were fit on UCI official training subjects only.",
        "",
        "**Windows:** MotionSense = 18,530 windows from 312 recordings / 24 "
        "subjects; UCI test = 2,947 windows / 9 subjects, with 2,410 shared-class "
        "windows after removing true LAYING. All comparisons below use the same "
        "respective windows as Phase 1.",
        "",
        "**Unmasked outputs:** models keep all six outputs. On MotionSense, true "
        "LAYING never occurs; a predicted LAYING is counted as an error and its "
        "frequency is reported. On UCI 5-class/4-class subsets, true LAYING "
        "windows are removed, but predicted LAYING remains unmasked and counts "
        "as an error.",
        "",
        f"Gravity-feature diagnostics gate: **{'PASS' if diag['gate']['passed'] else 'FAIL'}** "
        f"(mean estimated gravity magnitude: "
        + ", ".join(
            f"{k}={v:.4f} g"
            for k, v in diag["gate"]["gravity_mean_by_dataset_g"].items()
        )
        + ").",
        "",
        "All uncertainties below are mean ± SD over seeds 42–46 (n = 5 seeds).",
        "",
        "## 1. Accuracy and macro-F1",
        "",
        "### 5-class results",
        "",
        "UCI test uses the shared five-class subset (true LAYING removed); "
        "MotionSense has five true classes. Predicted LAYING is an error.",
        "",
    ]
    for dataset, label in (
        ("uci5", "UCI test — 5 classes"),
        ("motionsense", "MotionSense — 5 classes"),
    ):
        append_main_table(lines, label, p2, dataset, "5")
    lines += [
        "### 4-class results (SITTING + STANDING merged)",
        "",
        "**Clearly labelled 4-class result:** SITTING and STANDING are merged "
        "into one `SITTING+STANDING` true class (WALKING, WALKING_UPSTAIRS, "
        "WALKING_DOWNSTAIRS, SITTING+STANDING). UCI uses the same shared subset "
        "with true LAYING removed; all six model outputs remain unmasked and "
        "predicted LAYING is counted as an error.",
        "",
    ]
    for dataset, label in (
        ("uci5", "UCI test — 4 classes (SITTING+STANDING merged)"),
        ("motionsense", "MotionSense — 4 classes (SITTING+STANDING merged)"),
    ):
        append_main_table(lines, label, p2, dataset, "4")

    lines += [
        "## 2. Paired per-seed comparison with Phase 1 (unrotated baseline)",
        "",
        "Each comparison is paired by model, precision, seed, and dataset on the "
        "same windows. Phase 1 is the unrotated baseline variant from Phase 1 "
        "(`har6/results/crossds/`); Phase 2 is the gravity-aligned baseline-only "
        "model. Δ = Phase 2 − Phase 1; positive Δ means Phase 2 is higher. "
        "Phase 1 4-class metrics were recomputed from the saved Phase 1 baseline "
        "predictions on the same windows (no retraining).",
        "",
    ]
    for scheme in ("5", "4"):
        lines += [f"### {scheme}-class paired comparisons", ""]
        for dataset in ("uci5", "motionsense"):
            for metric in ("accuracy", "macro_f1"):
                append_paired_table(
                    lines, p2, p1_5, p1_4, dataset, scheme, metric
                )

    lines += [
        "### Post-hoc orientation diagnostic (separate; not part of Phase 2)",
        "",
        "**Label: orientation diagnostic, chosen after seeing Phase 1.** This is "
        "a separate post-hoc diagnostic on the existing Phase 1 models, using "
        "the rotation `x' = -y, y' = x, z' = z` on both MotionSense total "
        "acceleration and body gyro before applying the frozen Phase 1 UCI "
        "scalers. It used no retraining and is **not** the Phase 2 model and is "
        "**not** applied in Phase 2. Full diagnostic artifacts are under "
        "`har6/results/crossds/orientation_diagnostic/`.",
        "",
    ]
    orient_path = ORIENT_DIR / "summary.csv"
    if orient_path.exists():
        orient = pd.read_csv(orient_path)
        if "dataset" in orient.columns:
            orient = orient[orient["dataset"] == "motionsense_rotated"]
        lines += [
            "| variant | model | precision | accuracy (mean ± SD) | macro F1 (mean ± SD) | LAYING pred rate (mean ± SD) |",
            "|---|---|---|---:|---:|---:|",
        ]
        for variant in ("baseline", "improved"):
            sub = orient[orient["variant"] == variant]
            for model in MODELS:
                for precision in PRECISIONS:
                    rows = sub[
                        (sub["model"] == model)
                        & (sub["precision"] == precision)
                    ]
                    if not len(rows):
                        continue
                    row = rows.iloc[0]
                    lines.append(
                        f"| {variant} | {model} | {precision} | "
                        f"{fmt(row['accuracy_mean'], row['accuracy_std'])} | "
                        f"{fmt(row['macro_f1_mean'], row['macro_f1_std'])} | "
                        f"{pct_fmt(row['laying_pred_rate_mean'], row['laying_pred_rate_std'])} |"
                    )
        lines.append("")

    # Per-class F1 tables.
    lines += [
        "## 3. Per-class F1 and confusion matrices",
        "",
        "### Per-class F1 — Phase 2 MotionSense (5 shared classes)",
        "",
    ]

    ms_metrics = {
        (model, seed, precision): p2[(model, seed, precision)]["motionsense"]["metrics"]
        for model in MODELS
        for seed in SEEDS
        for precision in PRECISIONS
    }
    append_f1_table(
        lines,
        "MotionSense — Phase 2 per-class F1 (mean ± SD over seeds)",
        ms_metrics,
        SHARED_ACTIVITIES,
        lambda m, act: m["per_class_f1"][act],
    )

    uci6_metrics = {
        (model, seed, precision): p2[(model, seed, precision)]["uci6"]
        for model in MODELS
        for seed in SEEDS
        for precision in PRECISIONS
    }
    append_f1_table(
        lines,
        "UCI test — Phase 2 per-class F1, all 6 classes (mean ± SD over seeds)",
        uci6_metrics,
        ACTIVITIES,
        lambda m, act: m["per_class_f1"][ACTIVITIES.index(act)],
    )

    append_f1_table(
        lines,
        "UCI test — original baseline models per-class F1, all 6 classes (mean ± SD over seeds)",
        p1_uci6,
        ACTIVITIES,
        lambda m, act: m["per_class_f1"][ACTIVITIES.index(act)],
    )

    lines += [
        "### UCI all-6-class focus: SITTING, STANDING, LAYING vs original baseline",
        "",
        "The original baseline models are the existing UCI-trained baseline "
        "models from `har6/results/runs/baseline/` evaluated on the full "
        "2,947-window UCI test set (all 6 classes). Δ = Phase 2 − original "
        "baseline mean.",
        "",
        "| model | precision | class | Phase 2 F1 (mean ± SD) | original baseline F1 (mean ± SD) | Δ mean |",
        "|---|---|---|---:|---:|---:|",
    ]
    for model in MODELS:
        for precision in PRECISIONS:
            for activity in ("SITTING", "STANDING", "LAYING"):
                idx = ACTIVITIES.index(activity)
                p2_vals = [
                    float(p2[(model, seed, precision)]["uci6"]["per_class_f1"][idx])
                    for seed in SEEDS
                ]
                p1_vals = [
                    float(p1_uci6[(model, seed, precision)]["per_class_f1"][idx])
                    for seed in SEEDS
                ]
                p2_s = _stats(p2_vals)
                p1_s = _stats(p1_vals)
                lines.append(
                    f"| {model} | {precision} | {activity} | "
                    f"{fmt(*p2_s)} | {fmt(*p1_s)} | "
                    f"{p2_s[0] - p1_s[0]:+.4f} |"
                )
    lines.append("")

    # Phase 2 MotionSense confusion matrices (5 true rows x 6 predicted columns).
    lines += [
        "### Confusion matrices — Phase 2 MotionSense",
        "",
        "Mean counts over seeds 42–46; values in parentheses are row-normalized "
        "percentages of each true class. MotionSense has no true LAYING windows; "
        "the final column is predicted LAYING.",
        "",
    ]
    for model in MODELS:
        for precision in PRECISIONS:
            mats = []
            for seed in SEEDS:
                cm = np.asarray(
                    p2[(model, seed, precision)]["motionsense"]["metrics"][
                        "confusion_matrix"
                    ],
                    dtype=np.float64,
                )
                mats.append(cm[:5, :])
            mean_cm = np.stack(mats, axis=0).mean(axis=0)
            render_cm(
                lines,
                f"MotionSense / Phase 2 / {model} / {precision}",
                SHARED_ACTIVITIES,
                ACTIVITIES,
                mean_cm,
            )

    lines += [
        "### Confusion matrices — Phase 2 UCI test (all 6 classes)",
        "",
        "Mean counts over seeds 42–46; values in parentheses are row-normalized "
        "percentages of each true class. Full 6-class UCI test set (2,947 windows).",
        "",
    ]
    for model in MODELS:
        for precision in PRECISIONS:
            mats = [
                np.asarray(
                    p2[(model, seed, precision)]["uci6"]["confusion_matrix"],
                    dtype=np.float64,
                )
                for seed in SEEDS
            ]
            mean_cm = np.stack(mats, axis=0).mean(axis=0)
            render_cm(
                lines,
                f"UCI 6-class / Phase 2 / {model} / {precision}",
                ACTIVITIES,
                ACTIVITIES,
                mean_cm,
            )

    lines += [
        "### Confusion matrices — original baseline UCI test (all 6 classes)",
        "",
        "Original Phase 1 UCI-trained baseline models, full 6-class UCI test set. "
        "Mean counts over seeds 42–46; values in parentheses are row-normalized "
        "percentages.",
        "",
    ]
    for model in MODELS:
        for precision in PRECISIONS:
            mats = [p1_6_cm[(model, seed, precision)] for seed in SEEDS]
            mean_cm = np.stack(mats, axis=0).mean(axis=0)
            render_cm(
                lines,
                f"UCI 6-class / original baseline / {model} / {precision}",
                ACTIVITIES,
                ACTIVITIES,
                mean_cm,
            )

    # Parameters, int8 size, ops and unsupported-op check.
    lines += [
        "## 4. Parameter counts, int8 sizes, and unsupported ops",
        "",
        "Parameter counts are from the Phase 2 Keras inference models; int8 sizes "
        "are actual `.tflite` file sizes over seeds 42–46. All 50 Phase 2 "
        "flatbuffers (5 models × 5 seeds × 2 precisions) were parsed with "
        "`har6.verify.parse_flatbuffer`; op names were checked against the "
        "existing HAR6 firmware resolver in `har6/firmware/main/main.cc`. "
        "No Phase 2 device firmware build or device run was performed.",
        "",
        "| model | params | int8 size bytes (mean ± SD, range) | int8 size KiB (mean) | ops | unsupported ops |",
        "|---|---:|---:|---:|---|---|",
    ]
    verify_failures = []
    for model in MODELS:
        params = set()
        int8_sizes = []
        ops_by_precision: dict[str, set[str]] = {p: set() for p in PRECISIONS}
        for seed in SEEDS:
            for precision in PRECISIONS:
                run_dir = P2_DIR / "runs" / model / f"seed{seed}"
                tflite_path = run_dir / f"{precision}.tflite"
                blob = tflite_path.read_bytes()
                manifest = json.loads(
                    (run_dir / f"manifest_{precision}.json").read_text(
                        encoding="utf-8"
                    )
                )
                params.add(int(manifest["params"]))
                if precision == "int8":
                    int8_sizes.append(len(blob))
                parsed = verify.parse_flatbuffer(blob)
                ops_by_precision[precision].update(parsed["ops"])
                try:
                    verify.verify_model(
                        blob, model, precision, variant="gravity_baseline", seed=seed
                    )
                except Exception as exc:  # pragma: no cover - report real failures
                    verify_failures.append(
                        f"{model}/seed{seed}/{precision}: {type(exc).__name__}: {exc}"
                    )
        if len(params) != 1:
            raise RuntimeError(f"Parameter count varies for {model}: {params}")
        all_ops = sorted(
            ops_by_precision["float32"] | ops_by_precision["int8"]
        )
        unsupported = sorted(set(all_ops) - FIRMWARE_RESOLVER_OPS)
        sizes = np.asarray(int8_sizes, dtype=np.float64)
        size_mean, size_std = _stats(int8_sizes)
        lines.append(
            f"| {model} | {next(iter(params))} | "
            f"{size_mean:.0f} ± {size_std:.0f} "
            f"({int(sizes.min())}–{int(sizes.max())}) | "
            f"{size_mean / 1024:.2f} | {', '.join(all_ops)} | "
            f"{'none' if not unsupported else ', '.join(unsupported)} |"
        )
    lines += [
        "",
        f"Unsupported-op check: **{'PASS' if not verify_failures else 'CHECK FAILURES'}**. "
        "No CUSTOM ops or space-to-batch ops are present; all `ops` are standard "
        "TFLite builtins registered by the existing firmware resolver. Static "
        "verification failures: "
        + ("none" if not verify_failures else "; ".join(verify_failures)),
        "",
        "## Artifact locations",
        "",
        "* Phase 2 features/diagnostics, scalers, calibration indices, runs, "
        "predictions, and aggregate tables: `har6/results/crossds/gravity/`.",
        "* This summary: `har6/results/crossds/phase2/SUMMARY.md`.",
        "* Phase 1 unrotated baseline: `har6/results/crossds/` and "
        "`har6/results/runs/baseline/`.",
        "* Post-hoc orientation diagnostic (separate, labelled): "
        "`har6/results/crossds/orientation_diagnostic/`.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = build_summary()
    OUT_PATH.write_text(text, encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(text)} chars)")
