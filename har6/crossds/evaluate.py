"""Phase 1 evaluation of existing HAR6 models on MotionSense and UCI5."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, data, export, metrics as har_metrics, utils
from .metrics5 import ALL_LABELS, shared_classification_metrics, per_subject_metrics
from .preprocess import (
    LAYING_INDEX,
    SHARED_ACTIVITIES,
    SHARED_LABELS,
    FrozenScalers,
    load_frozen_scalers,
    load_motionsense,
)

CROSSDS_DIR = config.RESULTS_DIR / "crossds"
RUNS_OUT_DIR = CROSSDS_DIR / "runs"
PREDICTIONS_OUT_DIR = CROSSDS_DIR / "predictions"
MODELS = list(config.MODEL_NAMES)
VARIANTS = list(config.VARIANTS)
PRECISIONS = ("float32", "int8")
SEEDS = list(config.SEEDS)
LAYING_NAME = config.ACTIVITIES[LAYING_INDEX]


def _run_json_path(
    dataset: str, variant: str, model: str, seed: int, precision: str
) -> Path:
    return (
        RUNS_OUT_DIR
        / dataset
        / variant
        / model
        / f"seed{seed}"
        / f"{precision}.json"
    )


def _prediction_path(variant: str, model: str, seed: int, precision: str) -> Path:
    return (
        PREDICTIONS_OUT_DIR
        / "motionsense"
        / variant
        / model
        / f"seed{seed}"
        / f"{precision}.npy"
    )


def predict_chunks(
    blob: bytes,
    X: np.ndarray,
    S: np.ndarray | None = None,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Run the existing TFLite model in bounded batches."""
    outputs = []
    n = len(X)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        S_chunk = None if S is None else S[start:end]
        probs = export.predict(blob, X[start:end], S_chunk)
        outputs.append(np.asarray(probs, dtype=np.float32))
    result = np.concatenate(outputs, axis=0)
    if result.shape[0] != n:
        raise RuntimeError(f"Expected {n} predictions, got {result.shape[0]}")
    return result


def write_windows_meta(ms, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "row",
                "recording",
                "subject",
                "label",
                "activity",
                "start_after_trim",
            ]
        )
        for i in range(len(ms.y)):
            label = int(ms.y[i])
            writer.writerow(
                [
                    i,
                    ms.recordings[i],
                    int(ms.subjects[i]),
                    label,
                    config.ACTIVITIES[label],
                    int(ms.starts[i]),
                ]
            )


def evaluate_motionsense(
    motionsense_dir: Path | str | None = None,
    chunk_size: int = 1024,
    force: bool = False,
) -> None:
    ms = load_motionsense(motionsense_dir)
    scalers: FrozenScalers = load_frozen_scalers()
    X_signal = scalers.transform_signal(ms.X_raw)
    S_stats = scalers.transform_stats(ms.X_raw)
    CROSSDS_DIR.mkdir(parents=True, exist_ok=True)
    write_windows_meta(ms, CROSSDS_DIR / "windows_meta.csv")
    print(
        f"MotionSense: {len(ms.y)} windows from {ms.n_recordings} recordings, "
        f"{len(np.unique(ms.subjects))} subjects"
    )

    for variant in VARIANTS:
        use_stats = variant == "improved"
        S_arg = S_stats if use_stats else None
        for model in MODELS:
            for seed in SEEDS:
                for precision in PRECISIONS:
                    json_path = _run_json_path(
                        "motionsense", variant, model, seed, precision
                    )
                    pred_path = _prediction_path(
                        variant, model, seed, precision
                    )
                    if (
                        not force
                        and json_path.exists()
                        and pred_path.exists()
                    ):
                        print(
                            f"skip motionsense {variant}/{model}/seed{seed}/{precision}"
                        )
                        continue
                    tflite_path = (
                        config.RUNS_DIR
                        / variant
                        / model
                        / f"seed{seed}"
                        / f"{precision}.tflite"
                    )
                    blob = tflite_path.read_bytes()
                    probs = predict_chunks(
                        blob, X_signal, S_arg, chunk_size=chunk_size
                    )
                    preds = probs.argmax(axis=1).astype(np.int16)
                    metric = shared_classification_metrics(ms.y, preds)
                    per_subject = per_subject_metrics(ms.y, preds, ms.subjects)
                    record = {
                        "dataset": "motionsense",
                        "variant": variant,
                        "model": model,
                        "seed": int(seed),
                        "precision": precision,
                        "source_model": str(
                            tflite_path.relative_to(config.PROJECT_ROOT)
                        ),
                        "metrics": metric,
                        "per_subject": per_subject,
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


def evaluate_uci5(force: bool = False) -> None:
    """Evaluate saved UCI test predictions on the five shared classes."""
    raw = data.load_raw()
    y_test = np.asarray(raw["y_test"], dtype=np.int64)
    subj_test = np.asarray(raw["subj_test"], dtype=np.int64)
    mask = y_test != LAYING_INDEX
    y5 = y_test[mask]
    subj5 = subj_test[mask]
    print(
        f"UCI test shared-class subset: {len(y5)} of {len(y_test)} windows "
        "(true LAYING removed)"
    )

    for variant in VARIANTS:
        for model in MODELS:
            for seed in SEEDS:
                for precision in PRECISIONS:
                    json_path = _run_json_path(
                        "uci5", variant, model, seed, precision
                    )
                    if not force and json_path.exists():
                        print(f"skip uci5 {variant}/{model}/seed{seed}/{precision}")
                        continue
                    pred_path = (
                        config.RUNS_DIR
                        / variant
                        / model
                        / f"seed{seed}"
                        / f"predictions_{precision}.npy"
                    )
                    preds_full = np.load(pred_path)
                    if preds_full.shape[0] != len(y_test):
                        raise ValueError(
                            f"UCI prediction length mismatch in {pred_path}: "
                            f"{preds_full.shape[0]} != {len(y_test)}"
                        )
                    preds5 = preds_full[mask].astype(np.int64)
                    metric = shared_classification_metrics(y5, preds5)
                    per_subject = per_subject_metrics(y5, preds5, subj5)
                    record = {
                        "dataset": "uci5",
                        "variant": variant,
                        "model": model,
                        "seed": int(seed),
                        "precision": precision,
                        "source_predictions": str(
                            pred_path.relative_to(config.PROJECT_ROOT)
                        ),
                        "metrics": metric,
                        "per_subject": per_subject,
                    }
                    json_path.parent.mkdir(parents=True, exist_ok=True)
                    utils.write_json(json_path, record)
                    print(
                        f"uci5 {variant:8s} {model:12s} seed{seed} "
                        f"{precision:7s} acc={metric['accuracy']:.4f} "
                        f"macroF1={metric['macro_f1']:.4f} "
                        f"S/St={metric['static_macro_f1']:.4f} "
                        f"lay={metric['laying_pred_count']}"
                    )


def evaluate_all(
    motionsense_dir: Path | str | None = None,
    chunk_size: int = 1024,
    force: bool = False,
) -> None:
    evaluate_uci5(force=force)
    evaluate_motionsense(
        motionsense_dir=motionsense_dir, chunk_size=chunk_size, force=force
    )


def load_run_records() -> list[dict]:
    records = []
    if not RUNS_OUT_DIR.exists():
        return records
    for path in sorted(RUNS_OUT_DIR.rglob("*.json")):
        if path.name.startswith("split_manifest"):
            continue
        rec = utils.read_json(path)
        if rec and "metrics" in rec:
            records.append(rec)
    return records


def _metric_row(record: dict) -> dict:
    m = record["metrics"]
    row = {
        "dataset": record["dataset"],
        "variant": record["variant"],
        "model": record["model"],
        "precision": record["precision"],
        "seed": int(record["seed"]),
        "n_windows": int(m["n_windows"]),
        "accuracy": float(m["accuracy"]),
        "macro_f1": float(m["macro_f1"]),
        "static_macro_f1": float(m["static_macro_f1"]),
        "sitting_precision": float(m["sitting_precision"]),
        "sitting_recall": float(m["sitting_recall"]),
        "sitting_f1": float(m["sitting_f1"]),
        "standing_precision": float(m["standing_precision"]),
        "standing_recall": float(m["standing_recall"]),
        "standing_f1": float(m["standing_f1"]),
        "laying_pred_count": int(m["laying_pred_count"]),
        "laying_pred_rate": float(m["laying_pred_rate"]),
    }
    for activity in SHARED_ACTIVITIES:
        slug = activity.lower()
        row[f"f1_{slug}"] = float(m["per_class_f1"][activity])
        row[f"precision_{slug}"] = float(m["per_class_precision"][activity])
        row[f"recall_{slug}"] = float(m["per_class_recall"][activity])
        row[f"lay_from_{slug}"] = int(
            m["laying_pred_by_true_class"][activity]
        )
    return row


def _dataset_order(dataset: str) -> int:
    return {"motionsense": 0, "uci5": 1}.get(dataset, 99)


def _cell_order(variant: str) -> int:
    return {"baseline": 0, "improved": 1}.get(variant, 99)


def _model_order(model: str) -> int:
    try:
        return MODELS.index(model)
    except ValueError:
        return 99


def _precision_order(precision: str) -> int:
    return {"float32": 0, "int8": 1}.get(precision, 99)


def _fmt_ms(mean: float, std: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _summary_metrics(columns: list[str]) -> list[str]:
    base = [
        "accuracy",
        "macro_f1",
        "static_macro_f1",
        "sitting_precision",
        "sitting_recall",
        "sitting_f1",
        "standing_precision",
        "standing_recall",
        "standing_f1",
        "laying_pred_count",
        "laying_pred_rate",
    ]
    per_class = [
        f"f1_{a.lower()}" for a in SHARED_ACTIVITIES
    ] + [
        f"lay_from_{a.lower()}" for a in SHARED_ACTIVITIES
    ]
    return [c for c in base + per_class if c in columns]


def _aggregate_summary(
    df: pd.DataFrame, metrics_list: list[str]
) -> pd.DataFrame:
    rows = []
    group_cols = ["dataset", "variant", "model", "precision"]
    for keys, group in df.groupby(group_cols, sort=False):
        dataset, variant, model, precision = keys
        row = {
            "dataset": dataset,
            "variant": variant,
            "model": model,
            "precision": precision,
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in metrics_list:
            stats = har_metrics.summary_stats(group[metric].values)
            row[f"{metric}_mean"] = stats["mean"]
            row[f"{metric}_std"] = stats["std"]
            row[f"{metric}_ci95_low"] = stats["ci95_low"]
            row[f"{metric}_ci95_high"] = stats["ci95_high"]
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out["_dataset_order"] = out["dataset"].map(_dataset_order)
        out["_variant_order"] = out["variant"].map(_cell_order)
        out["_model_order"] = out["model"].map(_model_order)
        out["_precision_order"] = out["precision"].map(_precision_order)
        out = out.sort_values(
            ["_dataset_order", "_variant_order", "_precision_order", "_model_order"]
        ).drop(
            columns=[
                "_dataset_order",
                "_variant_order",
                "_model_order",
                "_precision_order",
            ]
        )
    return out.reset_index(drop=True)


def _aggregate_per_subject(
    records: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for rec in records:
        for ps in rec.get("per_subject", []):
            rows.append(
                {
                    "dataset": rec["dataset"],
                    "variant": rec["variant"],
                    "model": rec["model"],
                    "precision": rec["precision"],
                    "seed": int(rec["seed"]),
                    **{k: ps[k] for k in ps},
                }
            )
    detail = pd.DataFrame(rows)
    if not len(detail):
        return detail, pd.DataFrame()
    detail["_dataset_order"] = detail["dataset"].map(_dataset_order)
    detail["_variant_order"] = detail["variant"].map(_cell_order)
    detail["_model_order"] = detail["model"].map(_model_order)
    detail["_precision_order"] = detail["precision"].map(_precision_order)
    detail = detail.sort_values(
        [
            "_dataset_order",
            "_variant_order",
            "_precision_order",
            "_model_order",
            "subject",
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
    metric_cols = [
        "accuracy",
        "macro_f1",
        "static_macro_f1",
        "sitting_f1",
        "standing_f1",
        "laying_pred_count",
        "laying_pred_rate",
    ]
    summary_rows = []
    group_cols = ["dataset", "variant", "model", "precision", "subject"]
    for keys, group in detail.groupby(group_cols, sort=False):
        dataset, variant, model, precision, subject = keys
        row = {
            "dataset": dataset,
            "variant": variant,
            "model": model,
            "precision": precision,
            "subject": int(subject),
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in metric_cols:
            stats = har_metrics.summary_stats(group[metric].values)
            row[f"{metric}_mean"] = stats["mean"]
            row[f"{metric}_std"] = stats["std"]
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    if len(summary):
        summary["_dataset_order"] = summary["dataset"].map(_dataset_order)
        summary["_variant_order"] = summary["variant"].map(_cell_order)
        summary["_model_order"] = summary["model"].map(_model_order)
        summary["_precision_order"] = summary["precision"].map(_precision_order)
        summary = summary.sort_values(
            [
                "_dataset_order",
                "_variant_order",
                "_precision_order",
                "_model_order",
                "subject",
            ]
        ).drop(
            columns=[
                "_dataset_order",
                "_variant_order",
                "_model_order",
                "_precision_order",
            ]
        )
    return detail.reset_index(drop=True), summary.reset_index(drop=True)


def _confusion_matrices(
    records: list[dict],
) -> tuple[dict, dict]:
    per_run = {}
    grouped = {}
    for rec in records:
        key = (
            f"{rec['dataset']}/{rec['variant']}/{rec['model']}/"
            f"seed{rec['seed']}/{rec['precision']}"
        )
        cm = np.asarray(rec["metrics"]["confusion_matrix"], dtype=np.float64)
        per_run[key] = {
            "labels": rec["metrics"]["confusion_labels"],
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
            "labels": list(config.ACTIVITIES),
            "n_seeds": int(len(mats)),
            "mean_counts": mean_counts.tolist(),
            "sum_counts": sum_counts.astype(int).tolist(),
            "row_normalized_mean": row_norm.tolist(),
        }
    return per_run, aggregate


def _write_confusion_markdown(
    aggregate: dict, path: Path
) -> None:
    lines = [
        "# Confusion matrices (mean across seeds, row-normalized %)",
        "",
        "Rows are true labels 0-4 (the five shared classes); the last column",
        "is predictions of LAYING (index 5).  UCI5 has no true LAYING windows.",
        "Counts are the mean counts over the five seeds; values in brackets are",
        "row-normalized percentages of that true class.",
        "",
    ]
    # group by dataset, precision, variant, model order
    def parse_key(key):
        dataset, variant, model, precision = key.split("/")
        return (
            _dataset_order(dataset),
            _precision_order(precision),
            _cell_order(variant),
            _model_order(model),
            key,
        )

    for key in sorted(aggregate.keys(), key=parse_key):
        dataset, variant, model, precision = key.split("/")
        block = aggregate[key]
        counts = np.asarray(block["mean_counts"], dtype=np.float64)
        norms = np.asarray(block["row_normalized_mean"], dtype=np.float64)
        lines += [
            f"## {dataset} / {variant} / {model} / {precision}",
            "",
            "| true \\ pred | " + " | ".join(config.ACTIVITIES) + " |",
            "|---|" + "---:|" * len(config.ACTIVITIES),
        ]
        for i, true_name in enumerate(SHARED_ACTIVITIES):
            cells = []
            for j in range(len(ALL_LABELS)):
                cells.append(
                    f"{counts[i, j]:.1f} ({100*norms[i, j]:.1f}%)"
                )
            lines.append(f"| {true_name} | " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def aggregate_results() -> None:
    CROSSDS_DIR.mkdir(parents=True, exist_ok=True)
    records = load_run_records()
    if not records:
        raise RuntimeError(f"No run records found under {RUNS_OUT_DIR}")
    rows = [_metric_row(r) for r in records]
    df = pd.DataFrame(rows)
    df["_dataset_order"] = df["dataset"].map(_dataset_order)
    df["_variant_order"] = df["variant"].map(_cell_order)
    df["_model_order"] = df["model"].map(_model_order)
    df["_precision_order"] = df["precision"].map(_precision_order)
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
    per_run_path = CROSSDS_DIR / "per_run.csv"
    df.to_csv(per_run_path, index=False)

    metric_cols = _summary_metrics(list(df.columns))
    summary = _aggregate_summary(df, metric_cols)
    summary_path = CROSSDS_DIR / "summary.csv"
    summary.to_csv(summary_path, index=False)

    per_subject_detail, per_subject_summary = _aggregate_per_subject(records)
    per_subject_detail.to_csv(CROSSDS_DIR / "per_subject.csv", index=False)
    per_subject_summary.to_csv(
        CROSSDS_DIR / "per_subject_summary.csv", index=False
    )

    # Explicit LAYING-prediction table (including per-true-class breakdown).
    lay_cols = ["dataset", "variant", "model", "precision", "seed"]
    lay_metrics = [
        "n_windows",
        "laying_pred_count",
        "laying_pred_rate",
    ] + [
        f"lay_from_{a.lower()}" for a in SHARED_ACTIVITIES
    ]
    lay_detail = df[lay_cols + [c for c in lay_metrics if c in df.columns]].copy()
    lay_detail.to_csv(CROSSDS_DIR / "laying_predictions_detail.csv", index=False)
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
    pd.DataFrame(lay_rows).to_csv(
        CROSSDS_DIR / "laying_predictions.csv", index=False
    )

    # UCI5 vs MotionSense comparison table.
    compare_rows = []
    compare_metrics = [
        "accuracy",
        "macro_f1",
        "static_macro_f1",
        "sitting_f1",
        "standing_f1",
        "laying_pred_rate",
    ] + [f"f1_{a.lower()}" for a in SHARED_ACTIVITIES]
    for (variant, model, precision), group in df.groupby(
        ["variant", "model", "precision"], sort=False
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
                    "variant": variant,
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
        compare_df["_variant_order"] = compare_df["variant"].map(_cell_order)
        compare_df["_precision_order"] = compare_df["precision"].map(
            _precision_order
        )
        compare_df["_model_order"] = compare_df["model"].map(_model_order)
        compare_df = compare_df.sort_values(
            [
                "_variant_order",
                "_precision_order",
                "_model_order",
                "metric",
            ]
        ).drop(
            columns=[
                "_variant_order",
                "_precision_order",
                "_model_order",
            ]
        )
    compare_df.to_csv(
        CROSSDS_DIR / "uci_vs_motionsense.csv", index=False
    )

    cm_per_run, cm_aggregate = _confusion_matrices(records)
    utils.write_json(CROSSDS_DIR / "confusion_matrices.json", cm_per_run)
    utils.write_json(
        CROSSDS_DIR / "confusion_matrices_aggregate.json", cm_aggregate
    )
    _write_confusion_markdown(
        cm_aggregate, CROSSDS_DIR / "confusion_matrices.md"
    )

    _write_per_subject_markdown(
        per_subject_summary, CROSSDS_DIR / "per_subject_scores.md"
    )
    _write_summary_markdown(
        df,
        summary,
        compare_df,
        records,
        CROSSDS_DIR / "SUMMARY.md",
    )
    print(f"Wrote {per_run_path} ({len(df)} rows)")
    print(f"Wrote {summary_path} ({len(summary)} rows)")
    print(f"Wrote per-subject and comparison tables under {CROSSDS_DIR}")


def _write_per_subject_markdown(
    per_subject_summary: pd.DataFrame, path: Path
) -> None:
    lines = [
        "# Per-subject scores (mean ± SD over five seeds)",
        "",
        "Rows are subjects; values are mean ± SD over seeds 42-46.",
        "",
    ]
    def parse_key(k):
        return (
            _dataset_order(k[0]),
            _precision_order(k[3]),
            _cell_order(k[1]),
            _model_order(k[2]),
            k,
        )
    for key in sorted(
        per_subject_summary.groupby(
            ["dataset", "variant", "model", "precision"], sort=False
        ).groups.keys(),
        key=parse_key,
    ):
        dataset, variant, model, precision = key
        subset = per_subject_summary[
            (per_subject_summary["dataset"] == dataset)
            & (per_subject_summary["variant"] == variant)
            & (per_subject_summary["model"] == model)
            & (per_subject_summary["precision"] == precision)
        ].sort_values("subject")
        lines += [
            f"## {dataset} / {variant} / {model} / {precision}",
            "",
            "| subject | accuracy | macro F1 | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING rate |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, row in subset.iterrows():
            lines.append(
                f"| {int(row['subject'])} | "
                f"{_fmt_ms(row['accuracy_mean'], row['accuracy_std'])} | "
                f"{_fmt_ms(row['macro_f1_mean'], row['macro_f1_std'])} | "
                f"{_fmt_ms(row['static_macro_f1_mean'], row['static_macro_f1_std'])} | "
                f"{_fmt_ms(row['sitting_f1_mean'], row['sitting_f1_std'])} | "
                f"{_fmt_ms(row['standing_f1_mean'], row['standing_f1_std'])} | "
                f"{_fmt_ms(100*row['laying_pred_rate_mean'], 100*row['laying_pred_rate_std'], 2)}% |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_summary_markdown(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    compare_df: pd.DataFrame,
    records: list[dict],
    path: Path,
) -> None:
    lines = [
        "# HAR6 cross-dataset evaluation — Phase 1",
        "",
        "Existing UCI-trained float32 and int8 models (five canonical",
        "architectures, baseline and improved, seeds 42-46) evaluated on",
        "MotionSense with the frozen UCI training scalers. No retraining.",
        "",
        "MotionSense uses the five shared classes; true LAYING never occurs",
        "and a predicted LAYING is counted as an error. Models keep all six",
        "outputs unmasked.",
        "",
        "All metrics are mean ± SD over the five seeds (42-46).",
        "",
    ]

    # Headline table per precision.
    for precision in PRECISIONS:
        lines += [
            f"## MotionSense — {precision}",
            "",
            "| variant | model | accuracy | macro F1 (5) | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING pred rate |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        sub = summary[
            (summary["dataset"] == "motionsense")
            & (summary["precision"] == precision)
        ]
        for _, row in sub.iterrows():
            lines.append(
                f"| {row['variant']} | {row['model']} | "
                f"{_fmt_ms(row['accuracy_mean'], row['accuracy_std'])} | "
                f"{_fmt_ms(row['macro_f1_mean'], row['macro_f1_std'])} | "
                f"{_fmt_ms(row['static_macro_f1_mean'], row['static_macro_f1_std'])} | "
                f"{_fmt_ms(row['sitting_f1_mean'], row['sitting_f1_std'])} | "
                f"{_fmt_ms(row['standing_f1_mean'], row['standing_f1_std'])} | "
                f"{_fmt_ms(100*row['laying_pred_rate_mean'], 100*row['laying_pred_rate_std'], 2)}% |"
            )
        lines.append("")

    lines += [
        "## Per-class F1 on MotionSense (mean ± SD over seeds)",
        "",
    ]
    for precision in PRECISIONS:
        lines += [
            f"### {precision}",
            "",
            "| variant | model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING | STANDING |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        sub = summary[
            (summary["dataset"] == "motionsense")
            & (summary["precision"] == precision)
        ]
        for _, row in sub.iterrows():
            vals = []
            for activity in SHARED_ACTIVITIES:
                key = f"f1_{activity.lower()}"
                vals.append(
                    _fmt_ms(row[f"{key}_mean"], row[f"{key}_std"])
                )
            lines.append(
                f"| {row['variant']} | {row['model']} | " + " | ".join(vals) + " |"
            )
        lines.append("")

    lines += [
        "## UCI test vs MotionSense, same five shared classes",
        "",
        "UCI test windows with true LAYING removed; same 5-class metric code.",
        "",
        "| variant | model | precision | metric | MotionSense | UCI test (5) | delta UCI−Motion |",
        "|---|---|---|---|---:|---:|---:|",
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
                f"| {row['variant']} | {row['model']} | {row['precision']} | "
                f"{row['metric']} | "
                f"{_fmt_ms(row['motionsense_mean'], row['motionsense_std'])} | "
                f"{_fmt_ms(row['uci5_mean'], row['uci5_std'])} | "
                f"{row['delta_uci_minus_motion_mean']:+.4f} |"
            )
    lines += [
        "",
        "## LAYING prediction frequency on MotionSense (true LAYING absent)",
        "",
        "| variant | model | precision | predicted LAYING count | predicted LAYING rate |",
        "|---|---|---|---:|---:|",
    ]
    lay_summary = summary[summary["dataset"] == "motionsense"]
    for _, row in lay_summary.iterrows():
        count = f"{row['laying_pred_count_mean']:.1f} ± {row['laying_pred_count_std']:.1f}"
        rate = f"{100*row['laying_pred_rate_mean']:.2f}% ± {100*row['laying_pred_rate_std']:.2f}%"
        lines.append(
            f"| {row['variant']} | {row['model']} | {row['precision']} | "
            f"{count} | {rate} |"
        )
    lines += [
        "",
        "## Artifacts",
        "",
        "* `preprocessing_report.md` / `preprocessing_report.json` — per-channel",
        "  statistics, per-activity mean acceleration, magnitude gate.",
        "* `per_run.csv` — every dataset/model/variant/seed/precision run.",
        "* `summary.csv` — mean, SD and 95% CI over seeds.",
        "* `per_subject.csv`, `per_subject_summary.csv`, `per_subject_scores.md` —",
        "  per-subject scores, including mean ± SD over seeds.",
        "* `laying_predictions.csv`, `laying_predictions_detail.csv` —",
        "  LAYING-prediction frequency overall and by true class.",
        "* `uci_vs_motionsense.csv` — five-class UCI/MotionSense comparison.",
        "* `confusion_matrices.json`, `confusion_matrices_aggregate.json`,",
        "  `confusion_matrices.md` — 6×6 confusion matrices per run and per cell.",
        "* `runs/`, `predictions/`, `windows_meta.csv` — per-run records,",
        "  MotionSense predictions, and window provenance.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_phase1(
    motionsense_dir: Path | str | None = None,
    chunk_size: int = 1024,
    force: bool = False,
) -> None:
    from .diagnostics import run_diagnostics

    report = run_diagnostics(motionsense_dir)
    print(
        "Preprocessing gate:",
        "PASS" if report["gate"]["passed"] else "FAIL",
    )
    for key in ("motionsense", "uci_test"):
        print(f"  {key} overall mean acc magnitude: "
              f"{report[key]['overall_mean_acc_magnitude_g']:.4f} g")
    if not report["gate"]["passed"]:
        print("Stopping before model evaluation because of large mismatches:")
        for m in report["gate"]["mismatches"]:
            print(" -", m)
        raise SystemExit(2)
    evaluate_all(
        motionsense_dir=motionsense_dir,
        chunk_size=chunk_size,
        force=force,
    )
    aggregate_results()
