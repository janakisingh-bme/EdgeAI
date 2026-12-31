"""Phase 2: gravity-aligned 6-channel, baseline-only HAR6 variant."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, data, export, metrics as har_metrics, train, utils
from . import evaluate as phase1_eval
from .gravity import (
    FEATURE_CHANNELS,
    GRAVITY_CUTOFF_HZ,
    GRAVITY_ORDER,
    GravityScalers,
    fit_gravity_scalers,
    load_gravity_scalers,
    load_motionsense_features,
    scaler_dict,
    uci_gravity_features,
)
from .metrics5 import (
    MERGED_ACTIVITIES,
    merged_static_metrics,
    per_subject_metrics,
    shared_classification_metrics,
)
from .preprocess import (
    LAYING_INDEX,
    SHARED_ACTIVITIES,
    SHARED_LABELS,
)

GRAVITY_DIR = config.RESULTS_DIR / "crossds" / "gravity"
RUNS_OUT_DIR = GRAVITY_DIR / "runs"
PREDICTIONS_OUT_DIR = GRAVITY_DIR / "predictions"
MODELS = list(config.MODEL_NAMES)
SEEDS = list(config.SEEDS)
PRECISIONS = ("float32", "int8")
VARIANT = "gravity_baseline"


def _channel_statistics(X: np.ndarray) -> list[dict]:
    X = np.asarray(X, dtype=np.float64)
    flat = X.reshape(-1, X.shape[-1])
    rows = []
    for i, name in enumerate(FEATURE_CHANNELS):
        v = flat[:, i]
        rows.append(
            {
                "channel": name,
                "mean": float(v.mean()),
                "std": float(v.std()),
                "min": float(v.min()),
                "max": float(v.max()),
                "median": float(np.median(v)),
            }
        )
    return rows


def _activity_feature_statistics(
    X: np.ndarray, y: np.ndarray, dataset: str
) -> list[dict]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    rows = []
    for label in sorted(int(v) for v in np.unique(y)):
        mask = y == label
        block = X[mask]
        values = block.reshape(-1, block.shape[-1])
        row = {
            "dataset": dataset,
            "label": label,
            "activity": config.ACTIVITIES[label],
            "n_windows": int(mask.sum()),
        }
        for i, name in enumerate(FEATURE_CHANNELS):
            row[f"{name}_mean"] = float(values[:, i].mean())
            row[f"{name}_std"] = float(values[:, i].std())
        rows.append(row)
    return rows


def build_gravity_data():
    raw = data.load_raw()
    X_train_feat, train_info = uci_gravity_features(
        raw["X_train"], raw["y_train"], raw["subj_train"], "uci_train"
    )
    X_test_feat, test_info = uci_gravity_features(
        raw["X_test"], raw["y_test"], raw["subj_test"], "uci_test"
    )
    ms = load_motionsense_features()
    scalers = fit_gravity_scalers(X_train_feat)
    X_train = scalers.transform_signal(X_train_feat)
    X_test = scalers.transform_signal(X_test_feat)
    X_ms = scalers.transform_signal(ms.X_raw)
    y_train = raw["y_train"].astype(np.int64)
    y_test = raw["y_test"].astype(np.int64)
    subj_test = raw["subj_test"].astype(np.int64)
    calibration_indices = data.calibration_indices(
        y_train,
        n=config.CALIBRATION_WINDOWS,
        seed=config.CALIBRATION_SEED,
    )
    return {
        "raw": raw,
        "X_train_feat": X_train_feat,
        "X_test_feat": X_test_feat,
        "X_train": X_train,
        "X_test": X_test,
        "X_ms_feat": ms.X_raw,
        "X_ms": X_ms,
        "y_train": y_train,
        "y_test": y_test,
        "subj_test": subj_test,
        "ms": ms,
        "scalers": scalers,
        "calibration_indices": calibration_indices,
        "train_info": train_info,
        "test_info": test_info,
    }


def write_gravity_diagnostics(ds: dict, out_dir: Path = GRAVITY_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    scalers: GravityScalers = ds["scalers"]
    utils.write_json(out_dir / "scalers.json", scaler_dict(scalers))
    utils.write_json(
        out_dir / "calibration_indices.json",
        {"indices": ds["calibration_indices"].tolist()},
    )
    ms = ds["ms"]
    report = {
        "feature_channels": list(FEATURE_CHANNELS),
        "gravity_filter": {
            "type": "butterworth_lowpass",
            "order": GRAVITY_ORDER,
            "cutoff_hz": GRAVITY_CUTOFF_HZ,
            "sampling_rate_hz": 50.0,
            "causal": True,
        },
        "scalers": {
            "fit_split": "UCI-HAR official training subjects only",
            "signal_mean": scalers.signal_mean.tolist(),
            "signal_scale": scalers.signal_scale.tolist(),
        },
        "uci_train": {
            **ds["train_info"],
            "channel_statistics": _channel_statistics(ds["X_train_feat"]),
            "activity_statistics": _activity_feature_statistics(
                ds["X_train_feat"], ds["y_train"], "uci_train"
            ),
        },
        "uci_test": {
            **ds["test_info"],
            "channel_statistics": _channel_statistics(ds["X_test_feat"]),
            "activity_statistics": _activity_feature_statistics(
                ds["X_test_feat"], ds["y_test"], "uci_test"
            ),
        },
        "motionsense": {
            "source_dir": ms.source_dir,
            "n_recordings": int(ms.n_recordings),
            "n_windows": int(len(ms.y)),
            "n_subjects": int(len(np.unique(ms.subjects))),
            "gravity_mag_mean": ms.gravity_mag_mean,
            "gravity_mag_min": ms.gravity_mag_min,
            "gravity_mag_max": ms.gravity_mag_max,
            "channel_statistics": _channel_statistics(ms.X_raw),
            "activity_statistics": _activity_feature_statistics(
                ms.X_raw, ms.y, "motionsense"
            ),
        },
    }

    mismatches = []
    for key, X in (
        ("uci_train", ds["X_train_feat"]),
        ("uci_test", ds["X_test_feat"]),
        ("motionsense", ms.X_raw),
    ):
        if not np.all(np.isfinite(X)):
            mismatches.append(f"{key} features contain non-finite values")
    gravity_means = {
        "uci_train": ds["train_info"]["gravity_mag_mean"],
        "uci_test": ds["test_info"]["gravity_mag_mean"],
        "motionsense": ms.gravity_mag_mean,
    }
    for key, value in gravity_means.items():
        if not (0.75 <= value <= 1.25):
            mismatches.append(
                f"{key} mean estimated gravity magnitude {value:.3f} g "
                "outside [0.75, 1.25] g"
            )
    report["gate"] = {
        "gravity_mean_range_g": [0.75, 1.25],
        "gravity_mean_by_dataset_g": gravity_means,
        "passed": len(mismatches) == 0,
        "mismatches": mismatches,
    }
    utils.write_json(out_dir / "gravity_feature_report.json", report)

    lines = [
        "# Phase 2 gravity-aligned feature diagnostics",
        "",
        f"Gravity filter: causal {GRAVITY_ORDER}rd-order Butterworth "
        f"{GRAVITY_CUTOFF_HZ} Hz low-pass at 50 Hz.",
        "New scaler fit on UCI official training subjects only.",
        "",
        "## Counts and reconstruction",
        "",
    ]
    for key in ("uci_train", "uci_test"):
        info = report[key]
        lines.append(
            f"* {key}: {info['n_windows']} windows, {info['n_segments']} "
            f"continuous segments (windows min/median/max "
            f"{info['segment_windows_min']}/{info['segment_windows_median']}/"
            f"{info['segment_windows_max']}), overlap boundaries "
            f"{info['n_overlap_boundaries']}, max continuous overlap diff "
            f"{info['max_continuous_overlap_diff']:.2e}, mean gravity "
            f"{info['gravity_mag_mean']:.4f} g"
        )
    lines.append(
        f"* motionsense: {report['motionsense']['n_windows']} windows from "
        f"{ms.n_recordings} recordings, mean gravity "
        f"{ms.gravity_mag_mean:.4f} g"
    )
    lines += [
        "",
        "## Unscaled feature channel statistics",
        "",
        "| dataset | channel | mean | std | min | max |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key in ("uci_train", "uci_test", "motionsense"):
        for row in report[key]["channel_statistics"]:
            lines.append(
                f"| {key} | {row['channel']} | {row['mean']:+.4f} | "
                f"{row['std']:.4f} | {row['min']:+.4f} | {row['max']:+.4f} |"
            )
    lines += [
        "",
        "## Per-activity feature means",
        "",
        "| dataset | activity | windows | v_acc | h_acc | |a|-1 | v_gyro | h_gyro | |gyro| |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("uci_train", "uci_test", "motionsense"):
        for row in report[key]["activity_statistics"]:
            vals = " | ".join(
                f"{row[f'{name}_mean']:+.4f}" for name in FEATURE_CHANNELS
            )
            lines.append(
                f"| {key} | {row['activity']} | {row['n_windows']} | {vals} |"
            )
    gate = report["gate"]
    lines += [
        "",
        "## Gate",
        "",
        f"Mean gravity magnitude by dataset: "
        + ", ".join(f"{k}={v:.4f} g" for k, v in gravity_means.items()),
        f"Result: **{'PASS' if gate['passed'] else 'FAIL'}**",
    ]
    if gate["mismatches"]:
        lines += [""] + [f"* {m}" for m in gate["mismatches"]]
    lines.append("")
    (out_dir / "gravity_feature_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return report


def run_diagnostics(out_dir: Path = GRAVITY_DIR) -> dict:
    ds = build_gravity_data()
    report = write_gravity_diagnostics(ds, out_dir)
    print(
        "Gravity feature gate:",
        "PASS" if report["gate"]["passed"] else "FAIL",
    )
    for key, value in report["gate"]["gravity_mean_by_dataset_g"].items():
        print(f"  {key} mean estimated gravity magnitude: {value:.4f} g")
    for key in ("uci_train", "uci_test"):
        info = report[key]
        print(
            f"  {key}: {info['n_windows']} windows, {info['n_segments']} "
            f"segments, {info['n_overlap_boundaries']} overlap boundaries, "
            f"max continuous overlap diff "
            f"{info['max_continuous_overlap_diff']:.2e}"
        )
    print(
        f"  motionsense: {report['motionsense']['n_windows']} windows, "
        f"{report['motionsense']['n_recordings']} recordings"
    )
    for m in report["gate"]["mismatches"]:
        print(" -", m)
    return report


def _run_dir(model_name: str, seed: int) -> Path:
    return RUNS_OUT_DIR / model_name / f"seed{seed}"


def _pred_path(dataset: str, model_name: str, seed: int, precision: str) -> Path:
    return (
        PREDICTIONS_OUT_DIR
        / dataset
        / model_name
        / f"seed{seed}"
        / f"{precision}.npy"
    )


def train_gravity_runs(
    ds: dict,
    epochs: int = config.EPOCHS,
    seeds: list[int] | None = None,
    models: list[str] | None = None,
    force: bool = False,
    verbose: int = 2,
    chunk_size: int = 2048,
) -> None:
    seeds = list(config.SEEDS) if seeds is None else list(seeds)
    models = list(MODELS) if models is None else list(models)
    X_train = ds["X_train"]
    y_train = ds["y_train"]
    cal = ds["calibration_indices"]
    cw = train.class_weight_dict(1.0)
    ms = ds["ms"]
    PREDICTIONS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    total = len(models) * len(seeds)
    index = 0
    for model_name in models:
        if model_name not in config.MODEL_NAMES:
            raise ValueError(f"Unknown canonical model {model_name!r}")
        for seed in seeds:
            index += 1
            run_dir = _run_dir(model_name, seed)
            done_path = run_dir / "done.json"
            if done_path.exists() and not force:
                print(f"[{index}/{total}] skip gravity/{model_name}/seed{seed}")
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            started = time.time()
            utils.write_json(
                run_dir / "started.json",
                {
                    "variant": VARIANT,
                    "model": model_name,
                    "seed": seed,
                    "epochs": epochs,
                    "class_weight": 1.0,
                },
            )
            print(
                f"\n[{index}/{total}] gravity/{model_name}/seed{seed} "
                f"(weight=1.00, epochs={epochs})"
            )
            model, history, seconds = train.train_one(
                model_name,
                False,
                X_train,
                None,
                y_train,
                cw,
                seed=seed,
                epochs=epochs,
                verbose=verbose,
            )
            train.save_history(history, run_dir / "history.csv")
            inference = train.make_inference_model(model)
            f32 = export.convert_float32(inference)
            i8 = export.convert_int8(inference, X_train[cal], None)
            for precision, blob in (("float32", f32), ("int8", i8)):
                (run_dir / f"{precision}.tflite").write_bytes(blob)
                manifest = export.input_summary(blob)
                manifest["params"] = int(model.count_params())
                manifest["size_bytes"] = int(len(blob))
                manifest["epochs"] = int(epochs)
                utils.write_json(run_dir / f"manifest_{precision}.json", manifest)

                # UCI full 6-class test predictions and 5-class shared subset.
                preds_uci = phase1_eval.predict_chunks(
                    blob, ds["X_test"], None, chunk_size=chunk_size
                ).argmax(axis=1).astype(np.int16)
                uci6 = har_metrics.classification_metrics(
                    ds["y_test"], preds_uci
                )
                mask5 = ds["y_test"] != LAYING_INDEX
                uci5 = shared_classification_metrics(
                    ds["y_test"][mask5], preds_uci[mask5]
                )
                uci5_ps = per_subject_metrics(
                    ds["y_test"][mask5], preds_uci[mask5], ds["subj_test"][mask5]
                )
                uci4 = merged_static_metrics(
                    ds["y_test"][mask5], preds_uci[mask5]
                )

                # MotionSense shared 5-class and merged 4-class evaluation,
                # 6 outputs unmasked.
                preds_ms = phase1_eval.predict_chunks(
                    blob, ds["X_ms"], None, chunk_size=chunk_size
                ).argmax(axis=1).astype(np.int16)
                ms_metrics = shared_classification_metrics(ms.y, preds_ms)
                ms_metrics4 = merged_static_metrics(ms.y, preds_ms)
                ms_ps = per_subject_metrics(ms.y, preds_ms, ms.subjects)

                uci_pred_path = _pred_path(
                    "uci_test", model_name, seed, precision
                )
                ms_pred_path = _pred_path(
                    "motionsense", model_name, seed, precision
                )
                uci_pred_path.parent.mkdir(parents=True, exist_ok=True)
                ms_pred_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(uci_pred_path, preds_uci)
                np.save(ms_pred_path, preds_ms)

                record = {
                    "variant": VARIANT,
                    "model": model_name,
                    "seed": int(seed),
                    "precision": precision,
                    "class_weight": 1.0,
                    "bias": [0.0] * config.NUM_CLASSES,
                    "epochs": int(epochs),
                    "train_seconds": float(seconds),
                    "params": int(model.count_params()),
                    "manifest": manifest,
                    "uci6": uci6,
                    "uci5": {
                        "metrics": uci5,
                        "metrics4": uci4,
                        "per_subject": uci5_ps,
                    },
                    "motionsense": {
                        "metrics": ms_metrics,
                        "metrics4": ms_metrics4,
                        "per_subject": ms_ps,
                    },
                }
                utils.write_json(
                    run_dir / f"metrics_{precision}.json", record
                )
                print(
                    f"  {precision:7s} ms acc={ms_metrics['accuracy']:.4f} "
                    f"macroF1={ms_metrics['macro_f1']:.4f} "
                    f"S/St={ms_metrics['static_macro_f1']:.4f} "
                    f"lay={ms_metrics['laying_pred_count']} "
                    f"({100*ms_metrics['laying_pred_rate']:.2f}%) | "
                    f"uci5 acc={uci5['accuracy']:.4f} "
                    f"macroF1={uci5['macro_f1']:.4f} | "
                    f"ms4 acc={ms_metrics4['accuracy']:.4f} "
                    f"macroF1={ms_metrics4['macro_f1']:.4f} | "
                    f"uci4 acc={uci4['accuracy']:.4f} "
                    f"macroF1={uci4['macro_f1']:.4f} | "
                    f"uci6 acc={uci6['accuracy']:.4f} "
                    f"macroF1={uci6['macro_f1']:.4f}"
                )
            done = {
                "variant": VARIANT,
                "model": model_name,
                "seed": seed,
                "epochs": epochs,
                "class_weight": 1.0,
                "bias": [0.0] * config.NUM_CLASSES,
                "train_seconds": seconds,
                "params": int(model.count_params()),
                "wall_seconds": time.time() - started,
            }
            utils.write_json(run_dir / "done.json", done)
            del model


def _load_records() -> list[dict]:
    records = []
    for dataset in ("motionsense", "uci5"):
        for path in sorted(RUNS_OUT_DIR.rglob("metrics_*.json")):
            rec = utils.read_json(path)
            if not rec:
                continue
            block = rec[dataset]
            records.append(
                {
                    "dataset": dataset,
                    "variant": rec["variant"],
                    "model": rec["model"],
                    "seed": int(rec["seed"]),
                    "precision": rec["precision"],
                    "metrics": block["metrics"],
                    "metrics4": block["metrics4"],
                    "per_subject": block["per_subject"],
                }
            )
    return records


def _metric_row4(record: dict) -> dict:
    m = record["metrics4"]
    row = {
        "dataset": record["dataset"],
        "variant": record["variant"],
        "model": record["model"],
        "precision": record["precision"],
        "seed": int(record["seed"]),
        "n_windows": int(m["n_windows"]),
        "accuracy": float(m["accuracy"]),
        "macro_f1": float(m["macro_f1"]),
        "merged_static_precision": float(m["merged_static_precision"]),
        "merged_static_recall": float(m["merged_static_recall"]),
        "merged_static_f1": float(m["merged_static_f1"]),
        "laying_pred_count": int(m["laying_pred_count"]),
        "laying_pred_rate": float(m["laying_pred_rate"]),
    }
    for activity in MERGED_ACTIVITIES:
        slug = activity.lower().replace("+", "_plus_")
        row[f"f1_{slug}"] = float(m["per_class_f1"][activity])
        row[f"precision_{slug}"] = float(m["per_class_precision"][activity])
        row[f"recall_{slug}"] = float(m["per_class_recall"][activity])
    return row


def _summary_metrics4(columns: list[str]) -> list[str]:
    base = [
        "accuracy",
        "macro_f1",
        "merged_static_precision",
        "merged_static_recall",
        "merged_static_f1",
        "laying_pred_count",
        "laying_pred_rate",
    ]
    per_class = []
    for activity in MERGED_ACTIVITIES:
        slug = activity.lower().replace("+", "_plus_")
        per_class.extend([f"f1_{slug}", f"precision_{slug}", f"recall_{slug}"])
    return [c for c in base + per_class if c in columns]


def _write_summary_md(
    summary: pd.DataFrame,
    compare_df: pd.DataFrame,
    summary4: pd.DataFrame,
    compare4: pd.DataFrame,
    path: Path,
) -> None:
    fmt = phase1_eval._fmt_ms
    lines = [
        "# HAR6 cross-dataset evaluation ? Phase 2 (gravity-aligned)",
        "",
        "Gravity-aligned six-channel features, baseline-only recipe "
        "(no stats branch, class weight 1.0, no bias), five canonical "
        "architectures, seeds 42-46, float32 and int8.",
        "",
        "Features: vertical linear acceleration, horizontal linear "
        "acceleration magnitude, total acceleration magnitude minus 1, "
        "vertical gyro, horizontal gyro magnitude, gyro magnitude.",
        "",
        f"Gravity estimate: causal 3rd-order Butterworth "
        f"{GRAVITY_CUTOFF_HZ} Hz low-pass. New scaler and int8 calibration "
        "fit on UCI training subjects only. No post-hoc orientation rotation "
        "is applied in Phase 2.",
        "",
        "All metrics are mean ? SD over seeds 42-46. MotionSense has no "
        "true LAYING windows; predicted LAYING counts as an error and the "
        "six outputs remain unmasked.",
        "",
        "## 5-class results: MotionSense",
        "",
    ]
    for precision in PRECISIONS:
        lines += [
            f"### {precision}",
            "",
            "| model | accuracy | 5-class macro F1 | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING pred rate |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        sub = summary[
            (summary["dataset"] == "motionsense")
            & (summary["precision"] == precision)
        ]
        for _, row in sub.iterrows():
            lines.append(
                f"| {row['model']} | "
                f"{fmt(row['accuracy_mean'], row['accuracy_std'])} | "
                f"{fmt(row['macro_f1_mean'], row['macro_f1_std'])} | "
                f"{fmt(row['static_macro_f1_mean'], row['static_macro_f1_std'])} | "
                f"{fmt(row['sitting_f1_mean'], row['sitting_f1_std'])} | "
                f"{fmt(row['standing_f1_mean'], row['standing_f1_std'])} | "
                f"{fmt(100*row['laying_pred_rate_mean'], 100*row['laying_pred_rate_std'], 2)}% |"
            )
        lines.append("")

    lines += ["## 5-class results: UCI test (shared subset, true LAYING removed)", ""]
    for precision in PRECISIONS:
        lines += [
            f"### {precision}",
            "",
            "| model | accuracy | 5-class macro F1 | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING pred rate |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        sub = summary[
            (summary["dataset"] == "uci5")
            & (summary["precision"] == precision)
        ]
        for _, row in sub.iterrows():
            lines.append(
                f"| {row['model']} | "
                f"{fmt(row['accuracy_mean'], row['accuracy_std'])} | "
                f"{fmt(row['macro_f1_mean'], row['macro_f1_std'])} | "
                f"{fmt(row['static_macro_f1_mean'], row['static_macro_f1_std'])} | "
                f"{fmt(row['sitting_f1_mean'], row['sitting_f1_std'])} | "
                f"{fmt(row['standing_f1_mean'], row['standing_f1_std'])} | "
                f"{fmt(100*row['laying_pred_rate_mean'], 100*row['laying_pred_rate_std'], 2)}% |"
            )
        lines.append("")

    lines += ["## Per-class F1 (5-class)", ""]
    for dataset, dataset_label in (
        ("motionsense", "MotionSense"),
        ("uci5", "UCI test (shared 5-class subset)"),
    ):
        lines += [f"### {dataset_label}", ""]
        for precision in PRECISIONS:
            lines += [
                f"#### {precision}",
                "",
                "| model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING | STANDING |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            sub = summary[
                (summary["dataset"] == dataset)
                & (summary["precision"] == precision)
            ]
            for _, row in sub.iterrows():
                vals = [
                    fmt(row[f"f1_{a.lower()}_mean"], row[f"f1_{a.lower()}_std"])
                    for a in SHARED_ACTIVITIES
                ]
                lines.append(f"| {row['model']} | " + " | ".join(vals) + " |")
            lines.append("")

    lines += [
        "## UCI test vs MotionSense (same five shared classes)",
        "",
        "| model | precision | metric | MotionSense | UCI test (5) | delta UCI?Motion |",
        "|---|---|---|---:|---:|---:|",
    ]
    if len(compare_df):
        picked = compare_df[
            compare_df["metric"].isin(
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
                f"| {row['model']} | {row['precision']} | {row['metric']} | "
                f"{fmt(row['motionsense_mean'], row['motionsense_std'])} | "
                f"{fmt(row['uci5_mean'], row['uci5_std'])} | "
                f"{row['delta_uci_minus_motion_mean']:+.4f} |"
            )

    lines += [
        "",
        "## LAYING prediction frequency on MotionSense (true LAYING absent)",
        "",
        "| model | precision | predicted LAYING count | predicted LAYING rate |",
        "|---|---|---:|---:|",
    ]
    lay = summary[summary["dataset"] == "motionsense"]
    for _, row in lay.iterrows():
        lines.append(
            f"| {row['model']} | {row['precision']} | "
            f"{row['laying_pred_count_mean']:.1f} ? {row['laying_pred_count_std']:.1f} | "
            f"{100*row['laying_pred_rate_mean']:.2f}% ? {100*row['laying_pred_rate_std']:.2f}% |"
        )

    lines += [
        "",
        "## 4-class results (SITTING and STANDING merged)",
        "",
        "**Clearly labelled 4-class result:** SITTING and STANDING are merged "
        "into one `SITTING+STANDING` class, giving four true classes "
        "(WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING+STANDING). "
        "UCI uses the same shared subset with true LAYING removed. All six "
        "model outputs remain unmasked: a predicted LAYING is an error, not "
        "a fifth true class.",
        "",
        "### 4-class results: MotionSense",
        "",
    ]
    for precision in PRECISIONS:
        lines += [
            f"#### {precision}",
            "",
            "| model | 4-class accuracy | 4-class macro F1 | SITTING+STANDING F1 | LAYING pred rate |",
            "|---|---:|---:|---:|---:|",
        ]
        sub = summary4[
            (summary4["dataset"] == "motionsense")
            & (summary4["precision"] == precision)
        ]
        for _, row in sub.iterrows():
            lines.append(
                f"| {row['model']} | "
                f"{fmt(row['accuracy_mean'], row['accuracy_std'])} | "
                f"{fmt(row['macro_f1_mean'], row['macro_f1_std'])} | "
                f"{fmt(row['merged_static_f1_mean'], row['merged_static_f1_std'])} | "
                f"{fmt(100*row['laying_pred_rate_mean'], 100*row['laying_pred_rate_std'], 2)}% |"
            )
        lines.append("")

    lines += [
        "### 4-class results: UCI test (shared subset, true LAYING removed)",
        "",
    ]
    for precision in PRECISIONS:
        lines += [
            f"#### {precision}",
            "",
            "| model | 4-class accuracy | 4-class macro F1 | SITTING+STANDING F1 | LAYING pred rate |",
            "|---|---:|---:|---:|---:|",
        ]
        sub = summary4[
            (summary4["dataset"] == "uci5")
            & (summary4["precision"] == precision)
        ]
        for _, row in sub.iterrows():
            lines.append(
                f"| {row['model']} | "
                f"{fmt(row['accuracy_mean'], row['accuracy_std'])} | "
                f"{fmt(row['macro_f1_mean'], row['macro_f1_std'])} | "
                f"{fmt(row['merged_static_f1_mean'], row['merged_static_f1_std'])} | "
                f"{fmt(100*row['laying_pred_rate_mean'], 100*row['laying_pred_rate_std'], 2)}% |"
            )
        lines.append("")

    lines += ["### 4-class per-class F1", ""]
    for dataset, dataset_label in (
        ("motionsense", "MotionSense"),
        ("uci5", "UCI test (shared 4-class subset)"),
    ):
        lines += [f"#### {dataset_label}", ""]
        for precision in PRECISIONS:
            lines += [
                f"##### {precision}",
                "",
                "| model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING+STANDING |",
                "|---|---:|---:|---:|---:|",
            ]
            sub = summary4[
                (summary4["dataset"] == dataset)
                & (summary4["precision"] == precision)
            ]
            for _, row in sub.iterrows():
                slugs = [
                    a.lower().replace("+", "_plus_") for a in MERGED_ACTIVITIES
                ]
                vals = [
                    fmt(row[f"f1_{slug}_mean"], row[f"f1_{slug}_std"])
                    for slug in slugs
                ]
                lines.append(f"| {row['model']} | " + " | ".join(vals) + " |")
            lines.append("")

    lines += [
        "### 4-class: UCI test vs MotionSense",
        "",
        "| model | precision | metric | MotionSense | UCI test (5) | delta UCI?Motion |",
        "|---|---|---|---:|---:|---:|",
    ]
    if len(compare4):
        picked4 = compare4[
            compare4["metric"].isin(
                [
                    "accuracy",
                    "macro_f1",
                    "merged_static_f1",
                    "laying_pred_rate",
                ]
            )
        ]
        for _, row in picked4.iterrows():
            lines.append(
                f"| {row['model']} | {row['precision']} | {row['metric']} | "
                f"{fmt(row['motionsense_mean'], row['motionsense_std'])} | "
                f"{fmt(row['uci5_mean'], row['uci5_std'])} | "
                f"{row['delta_uci_minus_motion_mean']:+.4f} |"
            )

    lines += [
        "",
        "## UCI full six-class test set",
        "",
        "Reported in `uci6_per_run.csv`; these metrics include true LAYING.",
        "",
        "## Artifacts",
        "",
        "* `gravity_feature_report.md` / `.json` ? segment reconstruction, "
        "gravity diagnostics, unscaled feature statistics.",
        "* `scalers.json` ? new feature scaler fit on UCI training subjects.",
        "* `calibration_indices.json` ? int8 calibration windows from UCI train.",
        "* `runs/` ? per-model/seed metrics, histories, float32/int8 TFLite.",
        "* `predictions/` ? UCI test and MotionSense label predictions.",
        "* `per_run.csv`, `summary.csv` ? five-class per-run and seed summary.",
        "* `per_run_4class.csv`, `summary_4class.csv` ? clearly labelled "
        "4-class (SITTING+STANDING merged) per-run and seed summary.",
        "* `uci_vs_motionsense.csv`, `uci_vs_motionsense_4class.csv` ? "
        "5-class and 4-class UCI/MotionSense comparisons.",
        "* `uci6_per_run.csv` ? full six-class UCI test metrics per run.",
        "* `per_subject.csv`, `per_subject_summary.csv`, "
        "`per_subject_scores.md` ? per-subject mean ? SD over seeds (5-class).",
        "* `laying_predictions.csv`, `laying_predictions_detail.csv` ? "
        "LAYING prediction frequency and per-true-class breakdown.",
        "* `confusion_matrices*.json`, `confusion_matrices.md` ? 6?6 "
        "confusion matrices; `confusion_matrices_4class*` ? 4-class "
        "confusion with predicted LAYING as an extra error column.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _confusion_matrices4(records: list[dict]) -> tuple[dict, dict]:
    per_run = {}
    grouped = {}
    for rec in records:
        m = rec["metrics4"]
        key = (
            f"{rec['dataset']}/{rec['variant']}/{rec['model']}/"
            f"seed{rec['seed']}/{rec['precision']}"
        )
        cm = np.asarray(m["confusion_matrix"], dtype=np.float64)
        per_run[key] = {
            "labels": m["confusion_labels"],
            "prediction_labels": m["confusion_prediction_labels"],
            "matrix": cm.astype(int).tolist(),
        }
        gkey = (
            f"{rec['dataset']}/{rec['variant']}/{rec['model']}/"
            f"{rec['precision']}"
        )
        grouped.setdefault(gkey, []).append(cm)
    aggregate = {}
    for key, mats in sorted(grouped.items()):
        stack = np.stack(mats, axis=0)
        mean_counts = stack.mean(axis=0)
        sum_counts = stack.sum(axis=0)
        row_sums = mean_counts.sum(axis=1, keepdims=True)
        row_norm = np.divide(
            mean_counts,
            row_sums,
            out=np.zeros_like(mean_counts),
            where=row_sums > 0,
        )
        aggregate[key] = {
            "labels": list(MERGED_ACTIVITIES),
            "prediction_labels": list(MERGED_ACTIVITIES) + ["LAYING"],
            "n_seeds": int(len(mats)),
            "mean_counts": mean_counts.tolist(),
            "sum_counts": sum_counts.astype(int).tolist(),
            "row_normalized_mean": row_norm.tolist(),
        }
    return per_run, aggregate


def aggregate_gravity(out_dir: Path = GRAVITY_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = _load_records()
    if not records:
        raise RuntimeError(f"No Phase 2 run records found under {RUNS_OUT_DIR}")
    rows = [phase1_eval._metric_row(r) for r in records]
    df = pd.DataFrame(rows)
    for col, order in (
        ("_dataset_order", phase1_eval._dataset_order),
        ("_variant_order", phase1_eval._cell_order),
        ("_model_order", phase1_eval._model_order),
        ("_precision_order", phase1_eval._precision_order),
    ):
        df[col] = df[{"_dataset_order": "dataset", "_variant_order": "variant", "_model_order": "model", "_precision_order": "precision"}[col]].map(order)
    df = df.sort_values(
        [
            "_dataset_order",
            "_variant_order",
            "_precision_order",
            "_model_order",
            "seed",
        ]
    ).drop(
        columns=[
            "_dataset_order",
            "_variant_order",
            "_model_order",
            "_precision_order",
        ]
    )
    df.to_csv(out_dir / "per_run.csv", index=False)
    metric_cols = phase1_eval._summary_metrics(list(df.columns))
    summary = phase1_eval._aggregate_summary(df, metric_cols)
    summary.to_csv(out_dir / "summary.csv", index=False)

    # Clearly labelled 4-class results: SITTING and STANDING merged.
    rows4 = [_metric_row4(r) for r in records]
    df4 = pd.DataFrame(rows4)
    for col, order in (
        ("_dataset_order", phase1_eval._dataset_order),
        ("_variant_order", phase1_eval._cell_order),
        ("_model_order", phase1_eval._model_order),
        ("_precision_order", phase1_eval._precision_order),
    ):
        source = {
            "_dataset_order": "dataset",
            "_variant_order": "variant",
            "_model_order": "model",
            "_precision_order": "precision",
        }[col]
        df4[col] = df4[source].map(order)
    df4 = df4.sort_values(
        [
            "_dataset_order",
            "_variant_order",
            "_precision_order",
            "_model_order",
            "seed",
        ]
    ).drop(
        columns=[
            "_dataset_order",
            "_variant_order",
            "_model_order",
            "_precision_order",
        ]
    )
    df4.to_csv(out_dir / "per_run_4class.csv", index=False)
    metric_cols4 = _summary_metrics4(list(df4.columns))
    summary4 = phase1_eval._aggregate_summary(df4, metric_cols4)
    summary4.to_csv(out_dir / "summary_4class.csv", index=False)

    ps_detail, ps_summary = phase1_eval._aggregate_per_subject(records)
    ps_detail.to_csv(out_dir / "per_subject.csv", index=False)
    ps_summary.to_csv(out_dir / "per_subject_summary.csv", index=False)
    phase1_eval._write_per_subject_markdown(
        ps_summary, out_dir / "per_subject_scores.md"
    )

    cm_per_run, cm_agg = phase1_eval._confusion_matrices(records)
    utils.write_json(out_dir / "confusion_matrices.json", cm_per_run)
    utils.write_json(out_dir / "confusion_matrices_aggregate.json", cm_agg)
    phase1_eval._write_confusion_markdown(
        cm_agg, out_dir / "confusion_matrices.md"
    )

    # LAYING prediction tables.
    lay_cols = ["dataset", "variant", "model", "precision", "seed"]
    lay_metrics = [
        "n_windows",
        "laying_pred_count",
        "laying_pred_rate",
    ] + [f"lay_from_{a.lower()}" for a in SHARED_ACTIVITIES]
    lay_detail = df[lay_cols + [c for c in lay_metrics if c in df.columns]].copy()
    lay_detail.to_csv(out_dir / "laying_predictions_detail.csv", index=False)
    lay_rows = []
    for keys, group in lay_detail.groupby(
        ["dataset", "variant", "model", "precision"], sort=False
    ):
        row = dict(zip(["dataset", "variant", "model", "precision"], keys))
        for metric in lay_metrics[1:]:
            if metric in group.columns:
                stats = har_metrics.summary_stats(group[metric].values)
                row[f"{metric}_mean"] = stats["mean"]
                row[f"{metric}_std"] = stats["std"]
        lay_rows.append(row)
    pd.DataFrame(lay_rows).to_csv(out_dir / "laying_predictions.csv", index=False)

    compare_rows = []
    compare_metrics = [
        "accuracy",
        "macro_f1",
        "static_macro_f1",
        "sitting_f1",
        "standing_f1",
        "laying_pred_rate",
    ] + [f"f1_{a.lower()}" for a in SHARED_ACTIVITIES]
    for (model, precision), group in df.groupby(
        ["model", "precision"], sort=False
    ):
        motion = group[group["dataset"] == "motionsense"]
        uci = group[group["dataset"] == "uci5"]
        if not len(motion) or not len(uci):
            continue
        for metric in compare_metrics:
            if metric not in df.columns:
                continue
            m_stats = har_metrics.summary_stats(motion[metric].values)
            u_stats = har_metrics.summary_stats(uci[metric].values)
            compare_rows.append(
                {
                    "model": model,
                    "precision": precision,
                    "metric": metric,
                    "motionsense_mean": m_stats["mean"],
                    "motionsense_std": m_stats["std"],
                    "uci5_mean": u_stats["mean"],
                    "uci5_std": u_stats["std"],
                    "delta_uci_minus_motion_mean": u_stats["mean"]
                    - m_stats["mean"],
                }
            )
    compare_df = pd.DataFrame(compare_rows)
    if len(compare_df):
        compare_df["_model_order"] = compare_df["model"].map(
            phase1_eval._model_order
        )
        compare_df["_precision_order"] = compare_df["precision"].map(
            phase1_eval._precision_order
        )
        compare_df = compare_df.sort_values(
            ["_precision_order", "_model_order", "metric"]
        ).drop(columns=["_precision_order", "_model_order"])
    compare_df.to_csv(out_dir / "uci_vs_motionsense.csv", index=False)

    compare_rows4 = []
    compare_metrics4 = [
        "accuracy",
        "macro_f1",
        "merged_static_f1",
        "laying_pred_rate",
    ] + [f"f1_{a.lower().replace('+', '_plus_')}" for a in MERGED_ACTIVITIES]
    for (model, precision), group in df4.groupby(
        ["model", "precision"], sort=False
    ):
        motion = group[group["dataset"] == "motionsense"]
        uci = group[group["dataset"] == "uci5"]
        if not len(motion) or not len(uci):
            continue
        for metric in compare_metrics4:
            if metric not in df4.columns:
                continue
            m_stats = har_metrics.summary_stats(motion[metric].values)
            u_stats = har_metrics.summary_stats(uci[metric].values)
            compare_rows4.append(
                {
                    "model": model,
                    "precision": precision,
                    "metric": metric,
                    "motionsense_mean": m_stats["mean"],
                    "motionsense_std": m_stats["std"],
                    "uci5_mean": u_stats["mean"],
                    "uci5_std": u_stats["std"],
                    "delta_uci_minus_motion_mean": u_stats["mean"]
                    - m_stats["mean"],
                }
            )
    compare4 = pd.DataFrame(compare_rows4)
    if len(compare4):
        compare4["_model_order"] = compare4["model"].map(
            phase1_eval._model_order
        )
        compare4["_precision_order"] = compare4["precision"].map(
            phase1_eval._precision_order
        )
        compare4 = compare4.sort_values(
            ["_precision_order", "_model_order", "metric"]
        ).drop(columns=["_precision_order", "_model_order"])
    compare4.to_csv(out_dir / "uci_vs_motionsense_4class.csv", index=False)

    cm4_per_run, cm4_agg = _confusion_matrices4(records)
    utils.write_json(out_dir / "confusion_matrices_4class.json", cm4_per_run)
    utils.write_json(
        out_dir / "confusion_matrices_4class_aggregate.json", cm4_agg
    )

    # UCI full 6-class per-run table.
    uci6_rows = []
    for path in sorted(RUNS_OUT_DIR.rglob("metrics_*.json")):
        rec = utils.read_json(path)
        if not rec:
            continue
        m = rec["uci6"]
        uci6_rows.append(
            {
                "model": rec["model"],
                "seed": int(rec["seed"]),
                "precision": rec["precision"],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "static_macro_f1": m["static_macro_f1"],
                "sitting_f1": m["sitting_f1"],
                "standing_f1": m["standing_f1"],
                "sitting_to_standing": m["sitting_to_standing"],
                "standing_to_sitting": m["standing_to_sitting"],
            }
        )
    pd.DataFrame(uci6_rows).to_csv(out_dir / "uci6_per_run.csv", index=False)

    _write_summary_md(
        summary, compare_df, summary4, compare4, out_dir / "SUMMARY.md"
    )
    print(f"Wrote {out_dir / 'per_run.csv'} ({len(df)} rows)")
    print(f"Wrote {out_dir / 'summary.csv'} ({len(summary)} rows)")
    print(f"Wrote {out_dir / 'per_run_4class.csv'} ({len(df4)} rows)")
    print(f"Wrote {out_dir / 'summary_4class.csv'} ({len(summary4)} rows)")
    print(f"Wrote Phase 2 tables under {out_dir}")


def run_all(
    epochs: int = config.EPOCHS,
    seeds: list[int] | None = None,
    models: list[str] | None = None,
    force: bool = False,
    verbose: int = 2,
    chunk_size: int = 2048,
) -> None:
    ds = build_gravity_data()
    report = write_gravity_diagnostics(ds)
    print(
        "Gravity feature gate:",
        "PASS" if report["gate"]["passed"] else "FAIL",
    )
    for key, value in report["gate"]["gravity_mean_by_dataset_g"].items():
        print(f"  {key} mean gravity magnitude: {value:.4f} g")
    if not report["gate"]["passed"]:
        print("Stopping before training because of large mismatches:")
        for m in report["gate"]["mismatches"]:
            print(" -", m)
        raise SystemExit(2)
    train_gravity_runs(
        ds,
        epochs=epochs,
        seeds=seeds,
        models=models,
        force=force,
        verbose=verbose,
        chunk_size=chunk_size,
    )
    aggregate_gravity()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m har6.crossds.phase2",
        description="HAR6 Phase 2 gravity-aligned baseline-only evaluation.",
    )
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--seeds", default="42-46")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verbose", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=2048)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("diagnostics")
    sub.add_parser("train")
    sub.add_parser("aggregate")
    sub.add_parser("all")
    args = parser.parse_args(argv)
    seeds = utils.parse_seeds(args.seeds)
    models = utils.parse_names(args.models, config.MODEL_NAMES)
    if args.command == "diagnostics":
        report = run_diagnostics()
        return 0 if report["gate"]["passed"] else 2
    if args.command == "aggregate":
        aggregate_gravity()
        return 0
    if args.command == "train":
        ds = build_gravity_data()
        report = write_gravity_diagnostics(ds)
        if not report["gate"]["passed"]:
            print("Gravity feature gate FAILED")
            for m in report["gate"]["mismatches"]:
                print(" -", m)
            return 2
        train_gravity_runs(
            ds,
            epochs=args.epochs,
            seeds=seeds,
            models=models,
            force=args.force,
            verbose=args.verbose,
            chunk_size=args.chunk_size,
        )
        aggregate_gravity()
        return 0
    if args.command == "all":
        run_all(
            epochs=args.epochs,
            seeds=seeds,
            models=models,
            force=args.force,
            verbose=args.verbose,
            chunk_size=args.chunk_size,
        )
        return 0
    parser.error(f"Unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
