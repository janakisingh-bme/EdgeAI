"""One-shot RealWorld 2016 evaluation of the frozen HAR6 models.

Never called by preflight.  Evaluation requires ``approved=True``, requires
a passing preflight, refuses to overwrite existing evaluation output, and
re-verifies the frozen artifact hashes before any inference.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from .realworld_data import (
    ACC_STANDARD_GRAVITY,
    ACTIVITY_TO_LABEL,
    EVALUATION_DIR,
    FAMILIES,
    FEATURE_CHANNELS,
    LABEL_TO_ACTIVITY,
    MODELS,
    POSITIONS,
    PRECISIONS,
    PREFLIGHT_DIR,
    PRIMARY_POSITION,
    PROTOCOL_PATH,
    RAW_CHANNELS,
    REALWORLD_ACTIVITIES,
    SECONDARY_POSITION,
    SEEDS,
    iter_synchronized_trials,
    load_scalers,
    preprocess_segment_windows,
    tflite_path,
)

ACTIVITIES = tuple(config.ACTIVITIES)

PREDICTION_CHUNK_SIZE = 1024


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_frozen_artifacts() -> None:
    freeze_path = PREFLIGHT_DIR / "freeze_manifest.json"
    if not freeze_path.exists():
        raise RuntimeError("Preflight freeze manifest is missing")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze["protocol"].get("sha256") != _sha256(PROTOCOL_PATH):
        raise RuntimeError("PROTOCOL.md changed after preflight/freeze")
    for entry in freeze["tflite"]:
        path = config.PROJECT_ROOT / entry["path"]
        if not path.exists() or _sha256(path) != entry["sha256"]:
            raise RuntimeError(f"Frozen model changed or missing: {path}")
    for name, entry in freeze["scalers"].items():
        path = config.PROJECT_ROOT / entry["path"]
        if not path.exists() or _sha256(path) != entry["sha256"]:
            raise RuntimeError(f"Frozen scaler changed or missing: {path}")


def build_position_windows(position: str) -> dict:
    """Return scaled raw-channel and gravity windows for one position."""
    raw_scaler, gravity_scaler = load_scalers()
    raw_chunks = []
    gravity_chunks = []
    label_chunks = []
    subject_chunks = []
    for subject, activity, trial, meta, segments in iter_synchronized_trials(
        position
    ):
        label = ACTIVITY_TO_LABEL[activity]
        for segment in segments:
            raw_w, grav_w = preprocess_segment_windows(segment)
            n = int(raw_w.shape[0])
            if n == 0:
                continue
            raw_scaled = raw_scaler.transform_signal(raw_w)
            gravity_scaled = gravity_scaler.transform_signal(grav_w)
            raw_chunks.append(raw_scaled)
            gravity_chunks.append(gravity_scaled)
            label_chunks.append(np.full(n, label, dtype=np.int64))
            subject_chunks.append(np.full(n, subject, dtype=np.int64))
    if not raw_chunks:
        raise RuntimeError(f"No windows produced for position {position}")
    return {
        "raw_scaled": np.concatenate(raw_chunks, axis=0),
        "gravity_scaled": np.concatenate(gravity_chunks, axis=0),
        "y": np.concatenate(label_chunks, axis=0),
        "subjects": np.concatenate(subject_chunks, axis=0),
    }


def predict_chunks(
    blob: bytes, X: np.ndarray, chunk_size: int = PREDICTION_CHUNK_SIZE
) -> np.ndarray:
    from .. import export

    outputs = []
    for start in range(0, len(X), chunk_size):
        end = min(start + chunk_size, len(X))
        probs = export.predict(blob, X[start:end])
        outputs.append(np.asarray(probs, dtype=np.float32))
    result = np.concatenate(outputs, axis=0)
    if result.shape[0] != len(X):
        raise RuntimeError("Prediction chunk count mismatch")
    return result


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, n_true_classes: int
) -> dict:
    """Unmasked six-output metrics for a 6-class or 5-class (no lying) task.

    ``n_true_classes=6`` uses all six true classes.  ``n_true_classes=5``
    excludes true LAYING windows but retains the LAYING prediction column as
    an error (all outputs remain unmasked), matching the frozen cross-dataset
    convention.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred lengths differ")
    if n_true_classes not in (5, 6):
        raise ValueError("n_true_classes must be 5 or 6")
    if len(y_true) == 0:
        raise ValueError("No windows for metric computation")
    if np.any((y_true < 0) | (y_true >= n_true_classes)):
        raise ValueError("y_true contains a label outside the task classes")
    if np.any((y_pred < 0) | (y_pred >= 6)):
        raise ValueError("y_pred contains a label outside 0..5")

    cm = np.zeros((n_true_classes, 6), dtype=np.int64)
    for true_label in range(n_true_classes):
        for pred_label in range(6):
            cm[true_label, pred_label] = int(
                np.sum(
                    (y_true == true_label) & (y_pred == pred_label)
                )
            )

    total = int(cm.sum())
    assert total == len(y_true)
    tp = np.diag(cm[:, :n_true_classes]).astype(np.float64)
    row_sums = cm.sum(axis=1).astype(np.float64)
    col_sums = cm[:, :n_true_classes].sum(axis=0).astype(np.float64)
    fn = row_sums - tp
    fp = col_sums - tp
    precision = np.where((tp + fp) > 0, tp / (tp + fp), 0.0)
    recall = np.where((tp + fn) > 0, tp / (tp + fn), 0.0)
    f1 = np.where((2 * tp + fp + fn) > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    support = row_sums.astype(np.int64)
    class_names = [LABEL_TO_ACTIVITY[i] for i in range(n_true_classes)]

    return {
        "n_windows": int(total),
        "n_true_classes": int(n_true_classes),
        "accuracy": float(tp.sum() / total),
        "macro_f1": float(f1.mean()),
        "per_class_precision": {
            name: float(precision[i]) for i, name in enumerate(class_names)
        },
        "per_class_recall": {
            name: float(recall[i]) for i, name in enumerate(class_names)
        },
        "per_class_f1": {
            name: float(f1[i]) for i, name in enumerate(class_names)
        },
        "per_class_support": {
            name: int(support[i]) for i, name in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
        "true_labels": class_names,
        "prediction_labels": list(LABEL_TO_ACTIVITY),
        "laying_pred_count": int(cm[:, 5].sum()),
        "laying_pred_rate": float(cm[:, 5].sum() / total),
    }


def _task_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, subjects: np.ndarray
) -> dict:
    """Return 6-class and 5-class metrics plus per-subject scores."""
    results = {}
    for task_name, n_true in (("6class", 6), ("5class_no_lying", 5)):
        if n_true == 6:
            mask = np.ones(len(y_true), dtype=bool)
        else:
            mask = y_true != 5
        yt = y_true[mask]
        yp = y_pred[mask]
        subj = subjects[mask]
        metrics = classification_metrics(yt, yp, n_true)
        per_subject = []
        for subject in sorted(int(v) for v in np.unique(subj)):
            smask = subj == subject
            sm = classification_metrics(yt[smask], yp[smask], n_true)
            per_subject.append(
                {
                    "subject": int(subject),
                    "n_windows": sm["n_windows"],
                    "accuracy": sm["accuracy"],
                    "macro_f1": sm["macro_f1"],
                    "per_class_recall": sm["per_class_recall"],
                }
            )
        results[task_name] = {
            "metrics": metrics,
            "per_subject": per_subject,
        }
    return results


def _mean_std(values) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


def _ms(mean: float, std: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _render_summary(
    run_records: list[dict],
    per_seed_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    per_subject_summary: pd.DataFrame,
    cms_per_seed: dict,
    cms_mean: dict,
    y_counts: dict,
) -> str:
    lines: list[str] = [
        "# RealWorld 2016 zero-shot evaluation — frozen HAR6 models",
        "",
        "**Protocol:** `har6/results/crossds/realworld/PROTOCOL.md`. "
        "No retraining, tuning, scaler fitting or preprocessing changes. "
        "All values are mean ± SD over seeds 42–46 (sample SD).",
        "",
        "Primary position: **waist**. Secondary position: **thigh**. "
        "Positions are evaluated separately and never pooled.",
        "",
        "For 5-class (no lying) results, true LAYING windows are removed but "
        "all six model outputs remain unmasked; predicted LAYING is an error. "
        "Confusion matrices for 5-class have 5 true rows and 6 prediction "
        "columns (the last column is predicted LAYING).",
        "",
        "## Window counts",
        "",
        "| position | task | " + " | ".join(ACTIVITIES) + " | total |",
        "|---|---|" + "---:|" * (len(ACTIVITIES) + 1),
    ]
    for position in POSITIONS:
        for task, names in (
            ("6class", ACTIVITIES),
            ("5class_no_lying", ACTIVITIES[:5]),
        ):
            counts = y_counts[position][task]
            cells = [
                str(counts.get(name, 0)) if name in names else "—"
                for name in ACTIVITIES
            ]
            lines.append(
                f"| {position} | {task} | "
                + " | ".join(cells)
                + f" | {sum(counts.values())} |"
            )
    lines += [
        "",
        "## 1. Accuracy and macro-F1 (mean ± SD over 5 seeds)",
        "",
    ]
    for position in POSITIONS:
        role = "PRIMARY" if position == PRIMARY_POSITION else "SECONDARY"
        lines += [f"### {position} ({role})", ""]
        lines += [
            "| family | model | precision | 6-class accuracy | 6-class macro-F1 | "
            "5-class accuracy | 5-class macro-F1 |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        sub = summary_df[summary_df["position"] == position]
        for family in FAMILIES:
            for model in MODELS:
                for precision in PRECISIONS:
                    row6 = sub[
                        (sub["dataset"] == "6class")
                        & (sub["family"] == family)
                        & (sub["model"] == model)
                        & (sub["precision"] == precision)
                    ].iloc[0]
                    row5 = sub[
                        (sub["dataset"] == "5class_no_lying")
                        & (sub["family"] == family)
                        & (sub["model"] == model)
                        & (sub["precision"] == precision)
                    ].iloc[0]
                    lines.append(
                        f"| {family} | {model} | {precision} | "
                        f"{_ms(row6['accuracy_mean'], row6['accuracy_sd'])} | "
                        f"{_ms(row6['macro_f1_mean'], row6['macro_f1_sd'])} | "
                        f"{_ms(row5['accuracy_mean'], row5['accuracy_sd'])} | "
                        f"{_ms(row5['macro_f1_mean'], row5['macro_f1_sd'])} |"
                    )
        lines.append("")

    lines += [
        "## 2. Per-class recall (mean ± SD over 5 seeds)",
        "",
    ]
    for position in POSITIONS:
        for task_name, class_names in (
            ("6class", ACTIVITIES),
            ("5class_no_lying", ACTIVITIES[:5]),
        ):
            lines += [
                f"### {position} — {task_name}",
                "",
                "| family | model | precision | "
                + " | ".join(class_names)
                + " |",
                "|---|---|---|" + "---:|" * len(class_names),
            ]
            sub = summary_df[
                (summary_df["position"] == position)
                & (summary_df["dataset"] == task_name)
            ]
            for family in FAMILIES:
                for model in MODELS:
                    for precision in PRECISIONS:
                        row = sub[
                            (sub["family"] == family)
                            & (sub["model"] == model)
                            & (sub["precision"] == precision)
                        ].iloc[0]
                        cells = [
                            _ms(
                                row[f"recall_{name}_mean"],
                                row[f"recall_{name}_sd"],
                            )
                            for name in class_names
                        ]
                        lines.append(
                            f"| {family} | {model} | {precision} | "
                            + " | ".join(cells)
                            + " |"
                        )
            lines.append("")

    lines += [
        "## 3. Confusion matrices (mean counts over 5 seeds; row percentages)",
        "",
    ]

    def _append_cm(
        dataset: str,
        position: str,
        family: str,
        model: str,
        seed: str | int,
        cm: np.ndarray,
        true_names: list[str],
        pred_names: list[str],
    ) -> None:
        lines.append(
            f"#### {dataset} / {position} / {family} / {model} / {seed}"
        )
        lines.append("")
        lines.append(
            "| true \\ pred | "
            + " | ".join(pred_names)
            + " |"
        )
        lines.append("|---|" + "---:|" * len(pred_names))
        row_sums = cm.sum(axis=1)
        for i, true_name in enumerate(true_names):
            cells = []
            for j in range(len(pred_names)):
                rate = (
                    100.0 * cm[i, j] / row_sums[i]
                    if row_sums[i] > 0
                    else 0.0
                )
                cells.append(f"{cm[i, j]:.1f} ({rate:.1f}%)")
            lines.append(f"| {true_name} | " + " | ".join(cells) + " |")
        lines.append("")

    for position in POSITIONS:
        for task_name, n_true in (
            ("6class", 6),
            ("5class_no_lying", 5),
        ):
            true_names = list(ACTIVITIES[:n_true])
            pred_names = list(ACTIVITIES)
            for family in FAMILIES:
                for model in MODELS:
                    for precision in PRECISIONS:
                        key = (
                            f"{task_name}/{position}/{family}/"
                            f"{model}/{precision}"
                        )
                        cm = np.asarray(
                            cms_mean[key], dtype=np.float64
                        )
                        _append_cm(
                            task_name,
                            position,
                            family,
                            model,
                            "mean",
                            cm,
                            true_names,
                            pred_names,
                        )

    lines += [
        "## 4. Per-subject scores",
        "",
        "Per-subject accuracy and macro-F1 (mean ± SD over 5 seeds) for every "
        "position/family/model/precision/task/subject are saved in "
        "`per_subject_summary.csv`; per-seed subject scores are in "
        "`per_subject_per_seed.csv`. Per-seed overall metrics are in "
        "`metrics_per_seed.csv`; mean/SD aggregation is in "
        "`metrics_summary.csv`.",
        "",
        "Full mean confusion matrices are in `confusion_matrices_mean.json`; "
        "per-seed matrices are in `confusion_matrices_per_seed.json`; all "
        "per-seed prediction arrays are under `predictions/`.",
        "",
        "### Subject-level macro-F1 summary (range across subjects, mean ± SD over seeds)",
        "",
        "| position | task | family | model | precision | "
        "subject macro-F1 range | subject accuracy range |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for position in POSITIONS:
        for task_name in ("6class", "5class_no_lying"):
            for family in FAMILIES:
                for model in MODELS:
                    for precision in PRECISIONS:
                        sub = per_subject_summary[
                            (per_subject_summary["position"] == position)
                            & (per_subject_summary["dataset"] == task_name)
                            & (per_subject_summary["family"] == family)
                            & (per_subject_summary["model"] == model)
                            & (per_subject_summary["precision"] == precision)
                        ]
                        f1_lo = sub["macro_f1_mean"].min()
                        f1_hi = sub["macro_f1_mean"].max()
                        acc_lo = sub["accuracy_mean"].min()
                        acc_hi = sub["accuracy_mean"].max()
                        lines.append(
                            f"| {position} | {task_name} | {family} | "
                            f"{model} | {precision} | "
                            f"{f1_lo:.3f}–{f1_hi:.3f} | "
                            f"{acc_lo:.3f}–{acc_hi:.3f} |"
                        )
    lines.append("")
    return "\n".join(lines)


def run_evaluation(approved: bool = False) -> int:
    if not approved:
        raise RuntimeError(
            "Evaluation requires explicit --approved after user review of preflight"
        )
    if EVALUATION_DIR.exists() and any(EVALUATION_DIR.iterdir()):
        raise RuntimeError(
            f"Evaluation output already exists and will not be overwritten: "
            f"{EVALUATION_DIR}"
        )
    preflight_path = PREFLIGHT_DIR / "preflight.json"
    if not preflight_path.exists():
        raise RuntimeError("Preflight has not been run")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if not preflight.get("gate_passed"):
        raise RuntimeError("Preflight gate did not pass")
    _verify_frozen_artifacts()
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    (EVALUATION_DIR / "predictions").mkdir(parents=True, exist_ok=True)

    all_records = []
    per_seed_rows = []
    per_subject_rows = []
    cms_per_seed: dict = {}
    cms_mean: dict = {}
    y_counts: dict = {}

    for position in POSITIONS:
        print(f"Building / evaluating RealWorld position={position} ...", flush=True)
        data = build_position_windows(position)
        y = data["y"]
        subjects = data["subjects"]
        y_counts[position] = {}
        for task_name, n_true in (("6class", 6), ("5class_no_lying", 5)):
            mask = np.ones(len(y), dtype=bool) if n_true == 6 else y != 5
            counts = {}
            for label in range(n_true):
                name = LABEL_TO_ACTIVITY[label]
                counts[name] = int(np.sum(y[mask] == label))
            y_counts[position][task_name] = counts

        feature_by_family = {
            "gravity": data["gravity_scaled"],
            "raw_baseline": data["raw_scaled"],
        }
        for family in FAMILIES:
            X = feature_by_family[family]
            for model in MODELS:
                for seed in SEEDS:
                    for precision in PRECISIONS:
                        tpath = tflite_path(family, model, seed, precision)
                        probs = predict_chunks(
                            tpath.read_bytes(), X, PREDICTION_CHUNK_SIZE
                        )
                        preds = probs.argmax(axis=1).astype(np.int16)
                        pred_dir = (
                            EVALUATION_DIR
                            / "predictions"
                            / position
                            / family
                            / model
                            / f"seed{seed}"
                        )
                        pred_dir.mkdir(parents=True, exist_ok=True)
                        np.save(pred_dir / f"{precision}.npy", preds)

                        task_results = _task_metrics(y, preds, subjects)
                        for task_name, task_result in task_results.items():
                            m = task_result["metrics"]
                            rec = {
                                "dataset": task_name,
                                "position": position,
                                "family": family,
                                "model": model,
                                "seed": int(seed),
                                "precision": precision,
                                "metrics": m,
                                "per_subject": task_result["per_subject"],
                            }
                            all_records.append(rec)
                            row = {
                                "dataset": task_name,
                                "position": position,
                                "family": family,
                                "model": model,
                                "precision": precision,
                                "seed": int(seed),
                                "n_windows": m["n_windows"],
                                "accuracy": m["accuracy"],
                                "macro_f1": m["macro_f1"],
                                "laying_pred_count": m["laying_pred_count"],
                                "laying_pred_rate": m["laying_pred_rate"],
                            }
                            for name in m["per_class_recall"]:
                                row[f"recall_{name}"] = m[
                                    "per_class_recall"
                                ][name]
                                row[f"f1_{name}"] = m["per_class_f1"][name]
                                row[f"precision_{name}"] = m[
                                    "per_class_precision"
                                ][name]
                            per_seed_rows.append(row)
                            for ps in task_result["per_subject"]:
                                per_subject_rows.append(
                                    {
                                        "dataset": task_name,
                                        "position": position,
                                        "family": family,
                                        "model": model,
                                        "precision": precision,
                                        "seed": int(seed),
                                        "subject": ps["subject"],
                                        "n_windows": ps["n_windows"],
                                        "accuracy": ps["accuracy"],
                                        "macro_f1": ps["macro_f1"],
                                    }
                                )
                            key = (
                                f"{task_name}/{position}/{family}/"
                                f"{model}/{precision}"
                            )
                            cms_per_seed.setdefault(key, {})[str(seed)] = m[
                                "confusion_matrix"
                            ]

                        print(
                            f"  {position} {family:11s} {model:11s} "
                            f"seed{seed} {precision:7s} done",
                            flush=True,
                        )
        # free large arrays before next position
        del data

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_subject_seed_df = pd.DataFrame(per_subject_rows)
    per_seed_df.to_csv(EVALUATION_DIR / "metrics_per_seed.csv", index=False)
    per_subject_seed_df.to_csv(
        EVALUATION_DIR / "per_subject_per_seed.csv", index=False
    )

    # Summary aggregation over seeds.
    summary_rows = []
    for group_cols, group in per_seed_df.groupby(
        ["dataset", "position", "family", "model", "precision"],
        sort=False,
    ):
        dataset, position, family, model, precision = group_cols
        row = {
            "dataset": dataset,
            "position": position,
            "family": family,
            "model": model,
            "precision": precision,
            "n_seeds": int(group["seed"].nunique()),
            "n_windows": int(group["n_windows"].iloc[0]),
        }
        for metric in ("accuracy", "macro_f1", "laying_pred_rate"):
            mean, std = _mean_std(group[metric].values)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = std
        for col in group.columns:
            if col.startswith(("recall_", "f1_", "precision_")):
                mean, std = _mean_std(group[col].values)
                row[f"{col}_mean"] = mean
                row[f"{col}_sd"] = std
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(EVALUATION_DIR / "metrics_summary.csv", index=False)

    # Per-subject aggregation over seeds.
    ps_rows = []
    for group_cols, group in per_subject_seed_df.groupby(
        [
            "dataset",
            "position",
            "family",
            "model",
            "precision",
            "subject",
        ],
        sort=False,
    ):
        dataset, position, family, model, precision, subject = group_cols
        row = {
            "dataset": dataset,
            "position": position,
            "family": family,
            "model": model,
            "precision": precision,
            "subject": int(subject),
            "n_seeds": int(group["seed"].nunique()),
            "n_windows": int(group["n_windows"].iloc[0]),
        }
        for metric in ("accuracy", "macro_f1"):
            mean, std = _mean_std(group[metric].values)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = std
        ps_rows.append(row)
    per_subject_summary_df = pd.DataFrame(ps_rows)
    per_subject_summary_df.to_csv(
        EVALUATION_DIR / "per_subject_summary.csv", index=False
    )

    for key, by_seed in cms_per_seed.items():
        matrices = np.asarray(
            [by_seed[str(seed)] for seed in SEEDS], dtype=np.float64
        )
        cms_mean[key] = matrices.mean(axis=0).tolist()
        cms_per_seed[key] = by_seed

    (EVALUATION_DIR / "metrics_per_seed.json").write_text(
        json.dumps(all_records, indent=2), encoding="utf-8"
    )
    (EVALUATION_DIR / "confusion_matrices_per_seed.json").write_text(
        json.dumps(cms_per_seed, indent=2), encoding="utf-8"
    )
    (EVALUATION_DIR / "confusion_matrices_mean.json").write_text(
        json.dumps(cms_mean, indent=2), encoding="utf-8"
    )
    summary_text = _render_summary(
        all_records,
        per_seed_df,
        summary_df,
        per_subject_summary_df,
        cms_per_seed,
        cms_mean,
        y_counts,
    )
    (EVALUATION_DIR / "SUMMARY.md").write_text(
        summary_text, encoding="utf-8"
    )
    print(f"Wrote {EVALUATION_DIR / 'SUMMARY.md'}")
    return 0
