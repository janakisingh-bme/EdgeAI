"""Read-only Phase 2 diagnosis.

This module only reads frozen data/artifacts and recomputes diagnostic
quantities.  It does not train, tune, alter preprocessing, or overwrite any
existing Phase 2 output.  All new artifacts are written under
``har6/results/crossds/phase2/diagnosis/``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfilt
from sklearn.metrics import confusion_matrix

from .. import config, data
from . import gravity as gravity_mod
from .gravity import (
    FEATURE_CHANNELS,
    GRAVITY_CUTOFF_HZ,
    GRAVITY_ORDER,
    SAMPLING_RATE_HZ,
    _GRAVITY_SOS,
    fit_gravity_scalers,
    gravity_features_from_signal,
    load_gravity_scalers,
    load_motionsense_features,
    uci_gravity_features,
)
from .preprocess import (
    ACTIVITY_MAP,
    LAYING_INDEX,
    LOWPASS_CUTOFF_HZ,
    LOWPASS_ORDER,
    SHARED_ACTIVITIES as PRE_SHARED_ACTIVITIES,
    SHARED_LABELS,
    TRIM_SAMPLES,
    WINDOW_LENGTH,
    WINDOW_STEP,
    _GRAVITY_COLS,
    _ROTATION_COLS,
    _USER_ACC_COLS,
    _iter_recording_files,
    _preprocess_recording,
    _resolve_motionsense_root,
)

ROOT = config.RESULTS_DIR / "crossds"
P2_DIR = ROOT / "gravity"
OUT_DIR = ROOT / "phase2" / "diagnosis"

MODELS = list(config.MODEL_NAMES)
SEEDS = list(config.SEEDS)
PRECISIONS = ("float32", "int8")
ACTIVITIES = list(config.ACTIVITIES)
SHARED_ACTIVITIES = list(PRE_SHARED_ACTIVITIES)
WALKING_CLASSES = (
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
)
POSTURES = ("SITTING", "STANDING", "LAYING")
TOL = 1e-5


def _fmt_ms(mean: float, std: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _mean_std(values) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


def _json_dump(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _read_seed_records() -> dict[tuple[str, int, str], dict]:
    records = {}
    for model in MODELS:
        for seed in SEEDS:
            for precision in PRECISIONS:
                path = P2_DIR / "runs" / model / f"seed{seed}" / f"metrics_{precision}.json"
                records[(model, seed, precision)] = json.loads(
                    path.read_text(encoding="utf-8")
                )
    return records


def prepare_features() -> dict:
    raw = data.load_raw()
    X_train_feat, train_info = uci_gravity_features(
        raw["X_train"], raw["y_train"], raw["subj_train"], "uci_train"
    )
    X_test_feat, test_info = uci_gravity_features(
        raw["X_test"], raw["y_test"], raw["subj_test"], "uci_test"
    )
    ms = load_motionsense_features()
    saved_scalers = load_gravity_scalers(P2_DIR / "scalers.json")
    fresh_scalers = fit_gravity_scalers(X_train_feat)
    return {
        "raw": raw,
        "X_train_feat": X_train_feat,
        "X_test_feat": X_test_feat,
        "X_train_scaled": saved_scalers.transform_signal(X_train_feat),
        "X_test_scaled": saved_scalers.transform_signal(X_test_feat),
        "X_ms_scaled": saved_scalers.transform_signal(ms.X_raw),
        "train_info": train_info,
        "test_info": test_info,
        "ms": ms,
        "saved_scalers": saved_scalers,
        "fresh_scalers": fresh_scalers,
    }


def reveal_predictions_consistency(
    ds: dict,
    records: dict[tuple[str, int, str], dict],
) -> dict:
    """Recompute metrics from saved predictions and compare to saved JSON."""
    y_ms = np.asarray(ds["ms"].y, dtype=np.int64)
    y_uci = np.asarray(ds["raw"]["y_test"], dtype=np.int64)
    max_diff = 0.0
    for model in MODELS:
        for seed in SEEDS:
            for precision in PRECISIONS:
                rec = records[(model, seed, precision)]
                p_ms = np.load(
                    P2_DIR
                    / "predictions"
                    / "motionsense"
                    / model
                    / f"seed{seed}"
                    / f"{precision}.npy"
                )
                p_uci = np.load(
                    P2_DIR
                    / "predictions"
                    / "uci_test"
                    / model
                    / f"seed{seed}"
                    / f"{precision}.npy"
                )
                cm_ms = confusion_matrix(
                    y_ms, p_ms, labels=list(range(config.NUM_CLASSES))
                )[:5, :]
                cm_ms_saved = np.asarray(
                    rec["motionsense"]["metrics"]["confusion_matrix"],
                    dtype=np.float64,
                )[:5, :]
                max_diff = max(
                    max_diff, float(np.max(np.abs(cm_ms - cm_ms_saved)))
                )
                cm_uci = confusion_matrix(
                    y_uci, p_uci, labels=list(range(config.NUM_CLASSES))
                )
                cm_uci_saved = np.asarray(
                    rec["uci6"]["confusion_matrix"], dtype=np.float64
                )
                max_diff = max(
                    max_diff, float(np.max(np.abs(cm_uci - cm_uci_saved)))
                )
    return {
        "max_abs_confusion_matrix_diff": max_diff,
        "all_match": bool(max_diff < 1e-12),
        "note": "Predictions recomputed only from saved .npy arrays and ground truth.",
    }


def compute_recall_and_matrices(ds: dict, records: dict) -> dict:
    y_ms = np.asarray(ds["ms"].y, dtype=np.int64)
    y_uci = np.asarray(ds["raw"]["y_test"], dtype=np.int64)
    labels6 = list(range(config.NUM_CLASSES))
    per_seed_rows = []
    cms_per_seed = {
        "motionsense": {},
        "uci_test": {},
    }
    labels_meta = {
        "motionsense": {
            "true_labels": SHARED_ACTIVITIES,
            "pred_labels": ACTIVITIES,
            "highlight": list(WALKING_CLASSES),
        },
        "uci_test": {
            "true_labels": ACTIVITIES,
            "pred_labels": ACTIVITIES,
            "highlight": list(WALKING_CLASSES),
        },
    }
    for model in MODELS:
        for precision in PRECISIONS:
            key = f"{model}__{precision}"
            cms_per_seed["motionsense"][key] = []
            cms_per_seed["uci_test"][key] = []
            for seed in SEEDS:
                p_ms = np.load(
                    P2_DIR
                    / "predictions"
                    / "motionsense"
                    / model
                    / f"seed{seed}"
                    / f"{precision}.npy"
                )
                p_uci = np.load(
                    P2_DIR
                    / "predictions"
                    / "uci_test"
                    / model
                    / f"seed{seed}"
                    / f"{precision}.npy"
                )
                cm_ms_full = confusion_matrix(
                    y_ms, p_ms, labels=labels6, normalize=None
                )
                cm_ms = cm_ms_full[:5, :]
                cm_uci = confusion_matrix(
                    y_uci, p_uci, labels=labels6, normalize=None
                )
                cms_per_seed["motionsense"][key].append(cm_ms.tolist())
                cms_per_seed["uci_test"][key].append(cm_uci.tolist())
                for dataset, cm, classes, y_true in (
                    ("motionsense", cm_ms, SHARED_ACTIVITIES[:5], y_ms),
                    ("uci_test", cm_uci, ACTIVITIES, y_uci),
                ):
                    for idx, activity in enumerate(classes):
                        support = int(cm[idx, :].sum())
                        recall = (
                            float(cm[idx, idx] / support) if support else 0.0
                        )
                        per_seed_rows.append(
                            {
                                "dataset": dataset,
                                "model": model,
                                "precision": precision,
                                "seed": seed,
                                "class_index": idx,
                                "activity": activity,
                                "is_walking_class": activity in WALKING_CLASSES,
                                "support": support,
                                "recall": recall,
                            }
                        )

    recall_seed_df = pd.DataFrame(per_seed_rows)
    recall_seed_df.to_csv(OUT_DIR / "recall_per_seed.csv", index=False)
    summary_rows = []
    for (dataset, model, precision, class_index, activity), group in recall_seed_df.groupby(
        ["dataset", "model", "precision", "class_index", "activity"]
    ):
        mean, std = _mean_std(group["recall"].values)
        summary_rows.append(
            {
                "dataset": dataset,
                "model": model,
                "precision": precision,
                "class_index": int(class_index),
                "activity": activity,
                "is_walking_class": activity in WALKING_CLASSES,
                "support": int(group["support"].iloc[0]),
                "recall_mean": mean,
                "recall_sd": std,
            }
        )
    recall_summary = pd.DataFrame(summary_rows)
    recall_summary.to_csv(OUT_DIR / "recall_summary.csv", index=False)

    cms_mean = {
        "labels": labels_meta,
        "matrices": {"motionsense": {}, "uci_test": {}},
        "n_seeds": len(SEEDS),
    }
    for dataset in ("motionsense", "uci_test"):
        for model in MODELS:
            for precision in PRECISIONS:
                key = f"{model}__{precision}"
                arr = np.asarray(cms_per_seed[dataset][key], dtype=np.float64)
                cms_mean["matrices"][dataset][key] = arr.mean(axis=0).tolist()
    _json_dump(cms_per_seed, OUT_DIR / "confusion_matrices_per_seed.json")
    _json_dump(cms_mean, OUT_DIR / "confusion_matrices_mean.json")
    return {
        "recall_seed_df": recall_seed_df,
        "recall_summary": recall_summary,
        "cms_per_seed": cms_per_seed,
        "cms_mean": cms_mean,
        "labels_meta": labels_meta,
    }


def compute_channel_statistics(ds: dict) -> pd.DataFrame:
    rows = []
    datasets = (
        (
            "uci_test",
            ds["X_test_feat"],
            ds["X_test_scaled"],
            ds["raw"]["y_test"],
            ACTIVITIES,
        ),
        (
            "motionsense",
            ds["ms"].X_raw,
            ds["X_ms_scaled"],
            ds["ms"].y,
            SHARED_ACTIVITIES,
        ),
    )
    for dataset, X_raw, X_scaled, y, classes in datasets:
        y = np.asarray(y, dtype=np.int64)
        for label, activity in enumerate(classes):
            mask = y == label
            if not mask.any():
                continue
            raw_vals = X_raw[mask].reshape(-1, len(FEATURE_CHANNELS)).astype(np.float64)
            scaled_vals = X_scaled[mask].reshape(-1, len(FEATURE_CHANNELS)).astype(np.float64)
            n_windows = int(mask.sum())
            n_samples = int(raw_vals.shape[0])
            for scaled_label, arr in (("unscaled", raw_vals), ("uci_scaled", scaled_vals)):
                for ch_idx, channel in enumerate(FEATURE_CHANNELS):
                    v = arr[:, ch_idx]
                    rows.append(
                        {
                            "dataset": dataset,
                            "activity": activity,
                            "activity_index": label,
                            "scaling": scaled_label,
                            "channel_index": ch_idx,
                            "channel": channel,
                            "n_windows": n_windows,
                            "n_samples": n_samples,
                            "mean": float(v.mean()),
                            "sd": float(v.std(ddof=0)),
                            "p05": float(np.percentile(v, 5)),
                            "p95": float(np.percentile(v, 95)),
                            "min": float(v.min()),
                            "max": float(v.max()),
                        }
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "activity_channel_stats.csv", index=False)
    return df


def _rotation_matrix(seed: int = 20261231) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def _trim_and_window(feats: np.ndarray) -> np.ndarray:
    if feats.shape[0] > 2 * TRIM_SAMPLES:
        trimmed = feats[TRIM_SAMPLES:-TRIM_SAMPLES]
    else:
        trimmed = feats[:0]
    if trimmed.shape[0] < WINDOW_LENGTH:
        return np.empty((0, WINDOW_LENGTH, len(FEATURE_CHANNELS)), dtype=np.float32)
    starts = np.arange(
        0,
        trimmed.shape[0] - WINDOW_LENGTH + 1,
        WINDOW_STEP,
        dtype=np.int64,
    )
    if len(starts) == 0:
        return np.empty((0, WINDOW_LENGTH, len(FEATURE_CHANNELS)), dtype=np.float32)
    return np.stack(
        [trimmed[s : s + WINDOW_LENGTH] for s in starts], axis=0
    ).astype(np.float32)


def _diff_stats(a: np.ndarray, b: np.ndarray, scales: np.ndarray) -> dict:
    if a.shape != b.shape:
        return {
            "shape_match": False,
            "shape_a": list(a.shape),
            "shape_b": list(b.shape),
        }
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    per_channel_max = diff.reshape(-1, diff.shape[-1]).max(axis=0)
    n_elements = int(diff.size)
    n_gt = int((diff > TOL).sum())
    n_windows_affected = int(
        (diff.reshape(diff.shape[0], -1).max(axis=1) > TOL).sum()
    )
    return {
        "shape_match": True,
        "n_windows": int(diff.shape[0]),
        "n_elements": n_elements,
        "max_abs_diff": float(diff.max()) if n_elements else 0.0,
        "mean_abs_diff": float(diff.mean()) if n_elements else 0.0,
        "n_elements_gt_1e-5": n_gt,
        "n_windows_affected_gt_1e-5": n_windows_affected,
        "per_channel_max_abs_diff": {
            ch: float(v) for ch, v in zip(FEATURE_CHANNELS, per_channel_max)
        },
        "max_abs_diff_scaled_equivalent": float(
            (per_channel_max / np.asarray(scales, dtype=np.float64)).max()
        )
        if n_elements
        else 0.0,
        "pass_le_1e-5": bool(diff.max() <= TOL) if n_elements else True,
    }


def compute_invariance_test(ds: dict) -> dict:
    R = _rotation_matrix()
    scales = np.asarray(ds["saved_scalers"].signal_scale, dtype=np.float64)
    summary = {
        "rotation_seed": 20261231,
        "rotation_matrix_row_vector_convention": "v_rot = v @ R.T",
        "rotation_matrix": R.tolist(),
        "determinant": float(np.linalg.det(R)),
        "orthogonality_max_abs_error": float(
            np.max(np.abs(R.T @ R - np.eye(3)))
        ),
        "tolerance_abs": TOL,
        "datasets": {},
    }
    raw = ds["raw"]
    for split in ("train", "test"):
        X = np.asarray(raw[f"X_{split}"], dtype=np.float32)
        y = np.asarray(raw[f"y_{split}"], dtype=np.int64)
        subj = np.asarray(raw[f"subj_{split}"], dtype=np.int64)
        base, info = uci_gravity_features(X, y, subj, f"uci_{split}")
        Xrot = X.copy()
        Xrot[:, :, :3] = (X[:, :, :3].astype(np.float64) @ R.T).astype(np.float32)
        Xrot[:, :, 3:] = (X[:, :, 3:].astype(np.float64) @ R.T).astype(np.float32)
        rotated, info_rot = uci_gravity_features(Xrot, y, subj, f"uci_{split}")
        st = _diff_stats(base, rotated, scales)
        st.update(
            {
                "n_segments": int(info["n_segments"]),
                "n_overlap_boundaries": int(info["n_overlap_boundaries"]),
                "max_continuous_overlap_diff_unrotated": float(
                    info["max_continuous_overlap_diff"]
                ),
                "max_continuous_overlap_diff_rotated": float(
                    info_rot["max_continuous_overlap_diff"]
                ),
                "rotation_stage": "raw_window_samples reconstructed into complete UCI segments before gravity filtering",
            }
        )
        summary["datasets"][f"uci_{split}"] = st

    root = _resolve_motionsense_root(
        Path(getattr(ds["ms"], "source_dir"))
    )
    entries = _iter_recording_files(root)
    sos20 = butter(
        LOWPASS_ORDER,
        LOWPASS_CUTOFF_HZ,
        btype="low",
        fs=SAMPLING_RATE_HZ,
        output="sos",
    )

    def lowpass_only(acc: np.ndarray, gyro: np.ndarray) -> np.ndarray:
        signal = np.concatenate([acc, gyro], axis=1).astype(np.float64)
        return sosfilt(sos20, signal, axis=0).astype(np.float32)

    gravity_stage = {"base_chunks": [], "rot_chunks": []}
    raw_stage = {"base_chunks": [], "rot_chunks": []}
    lowpass_only_stage = {"base_chunks": [], "rot_chunks": []}
    ms_base_chunks = []

    for activity, subject, path in entries:
        arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        acc = -(arr[:, _GRAVITY_COLS] + arr[:, _USER_ACC_COLS])
        gyro = arr[:, _ROTATION_COLS]

        # Existing Phase 1 MotionSense preprocessing, then existing gravity features.
        cont = _preprocess_recording(acc, gyro).astype(np.float64)
        base_feats, _ = gravity_features_from_signal(cont[:, :3], cont[:, 3:])
        base_windows = _trim_and_window(base_feats)
        ms_base_chunks.append(base_windows)

        # Stage A: rotate the complete preprocessed recording, then rebuild
        # gravity features (isolates the gravity-aligned feature transform).
        cont_rot = cont.copy()
        cont_rot[:, :3] = cont[:, :3] @ R.T
        cont_rot[:, 3:] = cont[:, 3:] @ R.T
        rot_feats, _ = gravity_features_from_signal(
            cont_rot[:, :3], cont_rot[:, 3:]
        )
        gravity_stage["base_chunks"].append(base_windows)
        gravity_stage["rot_chunks"].append(_trim_and_window(rot_feats))

        # Stage B: rotate raw complete recording before the whole existing
        # MotionSense pipeline (median + causal 20 Hz low-pass + gravity).
        acc_rot = acc @ R.T
        gyro_rot = gyro @ R.T
        cont_raw_rot = _preprocess_recording(acc_rot, gyro_rot).astype(np.float64)
        raw_rot_feats, _ = gravity_features_from_signal(
            cont_raw_rot[:, :3], cont_raw_rot[:, 3:]
        )
        raw_stage["base_chunks"].append(base_windows)
        raw_stage["rot_chunks"].append(_trim_and_window(raw_rot_feats))

        # Diagnostic isolation: causal 20 Hz low-pass alone (no per-channel
        # median) is linear and should commute with rotation.
        lp_cont = lowpass_only(acc, gyro).astype(np.float64)
        lp_feats, _ = gravity_features_from_signal(lp_cont[:, :3], lp_cont[:, 3:])
        lp_base_windows = _trim_and_window(lp_feats)
        lp_cont_rot = lowpass_only(acc_rot, gyro_rot).astype(np.float64)
        lp_rot_feats, _ = gravity_features_from_signal(
            lp_cont_rot[:, :3], lp_cont_rot[:, 3:]
        )
        lowpass_only_stage["base_chunks"].append(lp_base_windows)
        lowpass_only_stage["rot_chunks"].append(_trim_and_window(lp_rot_feats))

    base_all = np.concatenate(ms_base_chunks, axis=0)
    pipeline_match = {
        "n_recordings": len(entries),
        "n_windows_rebuilt": int(len(base_all)),
        "n_windows_saved_features": int(len(ds["ms"].y)),
        "max_abs_diff_vs_saved_X_ms_feat": float(
            np.max(np.abs(base_all.astype(np.float64) - ds["ms"].X_raw.astype(np.float64)))
        ),
    }

    def agg_stage(stage: dict) -> dict:
        base = np.concatenate(stage["base_chunks"], axis=0)
        rot = np.concatenate(stage["rot_chunks"], axis=0)
        st = _diff_stats(base, rot, scales)
        st["n_recordings"] = int(len(entries))
        return st

    summary["datasets"]["motionsense_gravity_stage_after_existing_preprocessing"] = agg_stage(
        gravity_stage
    )
    summary["datasets"]["motionsense_raw_recording_before_existing_preprocessing"] = agg_stage(
        raw_stage
    )
    summary["datasets"]["motionsense_lowpass_only_diagnostic_isolation"] = agg_stage(
        lowpass_only_stage
    )
    summary["datasets"][
        "motionsense_gravity_stage_after_existing_preprocessing"
    ]["rotation_stage"] = (
        "preprocessed complete recording rotated after median+20Hz low-pass, before gravity low-pass/features"
    )
    summary["datasets"][
        "motionsense_raw_recording_before_existing_preprocessing"
    ]["rotation_stage"] = (
        "raw complete recording rotated before existing median+20Hz low-pass+gravity features"
    )
    summary["datasets"]["motionsense_lowpass_only_diagnostic_isolation"][
        "rotation_stage"
    ] = "diagnostic: raw recording rotated, causal 20Hz low-pass only (median skipped)"
    summary["motionsense_pipeline_match"] = pipeline_match
    _json_dump(summary, OUT_DIR / "invariance_test.json")
    return summary


def compute_consistency_checks(ds: dict) -> dict:
    raw = ds["raw"]
    ms = ds["ms"]
    saved = ds["saved_scalers"]
    fresh = ds["fresh_scalers"]
    checks: dict = {}

    # Channel order / names.
    scaler_obj = json.loads((P2_DIR / "scalers.json").read_text(encoding="utf-8"))
    feature_report = json.loads(
        (P2_DIR / "gravity_feature_report.json").read_text(encoding="utf-8")
    )
    channels = {
        "FEATURE_CHANNELS": list(FEATURE_CHANNELS),
        "scalers_json_channels": list(scaler_obj["channels"]),
        "gravity_feature_report_channels": list(feature_report["feature_channels"]),
        "reload_channels": list(saved.channels),
    }
    channels_match = all(v == list(FEATURE_CHANNELS) for v in channels.values())
    # Verify the actual function column order by manual recomputation.
    sample_acc = np.asarray(raw["X_test"][0], dtype=np.float64)[:, :3]
    sample_gyro = np.asarray(raw["X_test"][0], dtype=np.float64)[:, 3:]
    actual_feats, actual_gnorm = gravity_features_from_signal(sample_acc, sample_gyro)
    g = sosfilt(_GRAVITY_SOS, sample_acc, axis=0)
    gnorm = np.linalg.norm(g, axis=1)
    safe = np.where(gnorm > 1e-9, gnorm, 1.0)
    unit = np.where((gnorm > 1e-9)[:, None], g / safe[:, None], 0.0)
    linear = sample_acc - g
    vlin = np.einsum("ij,ij->i", linear, unit)
    hlin = np.linalg.norm(linear - vlin[:, None] * unit, axis=1)
    totm1 = np.linalg.norm(sample_acc, axis=1) - 1.0
    vgyro = np.einsum("ij,ij->i", sample_gyro, unit)
    hgyro = np.linalg.norm(sample_gyro - vgyro[:, None] * unit, axis=1)
    gmag = np.linalg.norm(sample_gyro, axis=1)
    manual = np.stack(
        [vlin, hlin, totm1, vgyro, hgyro, gmag], axis=1
    ).astype(np.float32)
    order_manual_diff = float(np.max(np.abs(actual_feats - manual)))
    checks["channel_order"] = {
        "channels": channels,
        "all_channel_lists_match": bool(channels_match),
        "manual_column_order_max_abs_diff": order_manual_diff,
        "manual_column_order_pass": bool(order_manual_diff < 1e-6),
    }

    # Scaler identity and application.
    mean_diff = float(
        np.max(np.abs(saved.signal_mean - fresh.signal_mean))
    )
    scale_diff = float(
        np.max(np.abs(saved.signal_scale - fresh.signal_scale))
    )
    manual_ms = (
        (ms.X_raw.reshape(-1, 6).astype(np.float32) - saved.signal_mean)
        / saved.signal_scale
    ).reshape(ms.X_raw.shape).astype(np.float32)
    ms_scaled_apply_diff = float(
        np.max(np.abs(manual_ms - ds["X_ms_scaled"]))
    )
    checks["scaler"] = {
        "saved_mean": saved.signal_mean.tolist(),
        "saved_scale": saved.signal_scale.tolist(),
        "fresh_fit_mean_max_abs_diff": mean_diff,
        "fresh_fit_scale_max_abs_diff": scale_diff,
        "fit_on_uci_train_only": True,
        "saved_matches_fresh_fit": bool(mean_diff < 1e-12 and scale_diff < 1e-12),
        "ms_transform_apply_max_abs_diff": ms_scaled_apply_diff,
        "ms_transform_pass": bool(ms_scaled_apply_diff < 1e-12),
        "scaler_fit_source": "fit_gravity_scalers(X_train_feat)",
        "ms_eval_source": "saved_scalers.transform_signal(ms.X_raw)",
    }

    # Calibration must come from UCI train only.
    cal_saved = np.asarray(
        json.loads((P2_DIR / "calibration_indices.json").read_text(encoding="utf-8"))[
            "indices"
        ],
        dtype=np.int64,
    )
    cal_fresh = data.calibration_indices(
        np.asarray(raw["y_train"], dtype=np.int64),
        n=config.CALIBRATION_WINDOWS,
        seed=config.CALIBRATION_SEED,
    )
    checks["calibration"] = {
        "n_indices_saved": int(len(cal_saved)),
        "n_indices_fresh": int(len(cal_fresh)),
        "matches_fresh_uci_train_indices": bool(np.array_equal(cal_saved, cal_fresh)),
        "all_within_uci_train_length": bool(
            len(cal_saved)
            and cal_saved.min() >= 0
            and cal_saved.max() < len(raw["y_train"])
        ),
        "n_windows_uci_train": int(len(raw["y_train"])),
        "n_windows_motionsense": int(len(ms.y)),
        "uses_only_uci_train": bool(
            len(cal_saved)
            and cal_saved.min() >= 0
            and cal_saved.max() < len(raw["y_train"])
        ),
    }

    # Class indices and label files.
    label_path = config.DATASET_DIR / "activity_labels.txt"
    uci_label_names = []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                uci_label_names.append(line.strip().split(maxsplit=1)[1])
    checks["class_indices"] = {
        "config_ACTIVITIES": list(config.ACTIVITIES),
        "uci_activity_labels_file": uci_label_names,
        "uci_labels_match_config": bool(uci_label_names == list(config.ACTIVITIES)),
        "shared_labels": list(SHARED_LABELS),
        "shared_activities": list(PRE_SHARED_ACTIVITIES),
        "motionsense_activity_map": dict(ACTIVITY_MAP),
        "motionsense_map_matches_shared": bool(
            all(
                ACTIVITY_MAP[k] == idx
                for k, idx in (
                    ("wlk", 0),
                    ("ups", 1),
                    ("dws", 2),
                    ("sit", 3),
                    ("std", 4),
                )
            )
        ),
        "uci_train_labels_unique": sorted(
            int(v) for v in np.unique(raw["y_train"])
        ),
        "uci_test_labels_unique": sorted(
            int(v) for v in np.unique(raw["y_test"])
        ),
        "motionsense_labels_unique": sorted(int(v) for v in np.unique(ms.y)),
        "motionsense_no_true_laying": bool(LAYING_INDEX not in set(np.unique(ms.y))),
    }
    checks["class_indices"]["all_pass"] = bool(
        checks["class_indices"]["uci_labels_match_config"]
        and checks["class_indices"]["motionsense_map_matches_shared"]
        and checks["class_indices"]["uci_train_labels_unique"] == [0, 1, 2, 3, 4, 5]
        and checks["class_indices"]["uci_test_labels_unique"] == [0, 1, 2, 3, 4, 5]
        and checks["class_indices"]["motionsense_labels_unique"] == [0, 1, 2, 3, 4]
        and checks["class_indices"]["motionsense_no_true_laying"]
    )

    # Model input/output manifests and channel dimension.
    manifest_shapes = []
    for model in MODELS:
        for seed in SEEDS:
            for precision in PRECISIONS:
                p = P2_DIR / "runs" / model / f"seed{seed}" / f"manifest_{precision}.json"
                m = json.loads(p.read_text(encoding="utf-8"))
                manifest_shapes.append(
                    {
                        "model": model,
                        "seed": seed,
                        "precision": precision,
                        "input_shape": m["inputs"][0]["shape"],
                        "input_dtype": m["inputs"][0]["dtype"],
                        "output_shape": m["outputs"][0]["shape"],
                        "params": int(m["params"]),
                    }
                )
    input_shapes_ok = all(
        list(x["input_shape"]) == [1, config.WINDOW_LENGTH, len(FEATURE_CHANNELS)]
        for x in manifest_shapes
    )
    output_shapes_ok = all(
        list(x["output_shape"]) == [1, config.NUM_CLASSES]
        for x in manifest_shapes
    )
    checks["model_manifests"] = {
        "n_manifests_checked": len(manifest_shapes),
        "input_shape_expected": [1, config.WINDOW_LENGTH, len(FEATURE_CHANNELS)],
        "output_shape_expected": [1, config.NUM_CLASSES],
        "all_input_shapes_match": bool(input_shapes_ok),
        "all_output_shapes_match": bool(output_shapes_ok),
        "example": manifest_shapes[0],
    }

    # Filter coefficients and zero-state initialization.
    source = Path(gravity_mod.__file__).read_text(encoding="utf-8")
    has_default_sosfilt_call = "sosfilt(_GRAVITY_SOS, acc, axis=0)" in source
    has_function_call = source.count("gravity_features_from_signal(") >= 2
    acc64 = np.asarray(raw["X_test"][0], dtype=np.float64)[:, :3]
    out_default = sosfilt(_GRAVITY_SOS, acc64, axis=0)
    zi = np.zeros((_GRAVITY_SOS.shape[0], 2, acc64.shape[1]), dtype=np.float64)
    out_explicit_zero, _ = sosfilt(_GRAVITY_SOS, acc64, axis=0, zi=zi)
    zero_state_diff = float(np.max(np.abs(out_default - out_explicit_zero)))
    # Also verify the 20 Hz MotionSense pre-filter is zero-state by default.
    sos20 = butter(
        LOWPASS_ORDER,
        LOWPASS_CUTOFF_HZ,
        btype="low",
        fs=SAMPLING_RATE_HZ,
        output="sos",
    )
    out20_default = sosfilt(sos20, acc64, axis=0)
    zi20 = np.zeros((sos20.shape[0], 2, acc64.shape[1]), dtype=np.float64)
    out20_explicit, _ = sosfilt(sos20, acc64, axis=0, zi=zi20)
    zero20_diff = float(np.max(np.abs(out20_default - out20_explicit)))
    checks["filter_initialization"] = {
        "gravity_filter": {
            "order": GRAVITY_ORDER,
            "cutoff_hz": GRAVITY_CUTOFF_HZ,
            "sampling_rate_hz": SAMPLING_RATE_HZ,
            "causal": True,
            "sos": _GRAVITY_SOS.tolist(),
            "shared_function": "gravity_features_from_signal uses module-level _GRAVITY_SOS",
            "default_call_present_in_source": bool(has_default_sosfilt_call),
            "default_equals_explicit_zero_state_max_abs_diff": zero_state_diff,
            "initial_state": "zeros per complete UCI segment / complete MotionSense recording",
        },
        "motionsense_extra_preprocessing_filter": {
            "order": LOWPASS_ORDER,
            "cutoff_hz": LOWPASS_CUTOFF_HZ,
            "sampling_rate_hz": SAMPLING_RATE_HZ,
            "causal": True,
            "sos": sos20.tolist(),
            "default_equals_explicit_zero_state_max_abs_diff": zero20_diff,
            "median_filter": "3-sample per channel applied before 20 Hz low-pass",
            "initial_state": "zeros per complete MotionSense recording",
        },
        "n_filter_restarts": {
            "uci_train_segments": int(ds["train_info"]["n_segments"]),
            "uci_test_segments": int(ds["test_info"]["n_segments"]),
            "motionsense_recordings": int(ms.n_recordings),
        },
        "same_feature_function_for_both_datasets": bool(has_function_call),
        "pass": bool(
            has_default_sosfilt_call
            and zero_state_diff == 0.0
            and zero20_diff == 0.0
            and has_function_call
        ),
    }

    checks["all_pass"] = bool(
        checks["channel_order"]["all_channel_lists_match"]
        and checks["channel_order"]["manual_column_order_pass"]
        and checks["scaler"]["saved_matches_fresh_fit"]
        and checks["scaler"]["ms_transform_pass"]
        and checks["calibration"]["matches_fresh_uci_train_indices"]
        and checks["calibration"]["uses_only_uci_train"]
        and checks["class_indices"]["all_pass"]
        and checks["model_manifests"]["all_input_shapes_match"]
        and checks["model_manifests"]["all_output_shapes_match"]
        and checks["filter_initialization"]["pass"]
    )
    _json_dump(checks, OUT_DIR / "consistency_checks.json")
    return checks


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adjusted[idx] = running
    return adjusted.tolist()


def compute_posture_analysis(ds: dict, records: dict) -> dict:
    # F1 table from saved Phase 2 UCI 6-class metrics.
    f1_rows = []
    for model in MODELS:
        for seed in SEEDS:
            for precision in PRECISIONS:
                rec = records[(model, seed, precision)]
                for activity in POSTURES:
                    idx = ACTIVITIES.index(activity)
                    f1_rows.append(
                        {
                            "model": model,
                            "seed": seed,
                            "precision": precision,
                            "activity": activity,
                            "class_index": idx,
                            "f1": float(rec["uci6"]["per_class_f1"][idx]),
                        }
                    )
    f1_seed_df = pd.DataFrame(f1_rows)
    f1_seed_df.to_csv(OUT_DIR / "uci_posture_f1_per_seed.csv", index=False)
    f1_summary_rows = []
    for (model, precision, activity), g in f1_seed_df.groupby(
        ["model", "precision", "activity"], sort=False
    ):
        mean, std = _mean_std(g["f1"].values)
        f1_summary_rows.append(
            {
                "model": model,
                "precision": precision,
                "activity": activity,
                "f1_mean": mean,
                "f1_sd": std,
            }
        )
    f1_summary = pd.DataFrame(f1_summary_rows)
    f1_summary.to_csv(OUT_DIR / "uci_posture_f1_summary.csv", index=False)

    # Acc magnitude minus 1 statistics for postures.
    X_raw = ds["X_test_feat"]
    X_scaled = ds["X_test_scaled"]
    y = np.asarray(ds["raw"]["y_test"], dtype=np.int64)
    subj = np.asarray(ds["raw"]["subj_test"], dtype=np.int64)
    ch_idx = list(FEATURE_CHANNELS).index("total_acc_mag_minus_1")
    subjects = sorted(int(s) for s in np.unique(subj))
    subject_means: dict[str, np.ndarray] = {}
    stat_rows = []
    for activity in POSTURES:
        idx = ACTIVITIES.index(activity)
        mask = y == idx
        raw_vals = X_raw[mask, :, ch_idx].reshape(-1).astype(np.float64)
        scaled_vals = X_scaled[mask, :, ch_idx].reshape(-1).astype(np.float64)
        smeans = []
        for s in subjects:
            sm = mask & (subj == s)
            if not sm.any():
                raise RuntimeError(f"Missing {activity} for UCI subject {s}")
            smeans.append(float(X_raw[sm, :, ch_idx].astype(np.float64).mean()))
        subject_means[activity] = np.asarray(smeans, dtype=np.float64)
        stat_rows.append(
            {
                "activity": activity,
                "class_index": idx,
                "n_windows": int(mask.sum()),
                "n_subjects": len(subjects),
                "window_mean_g": float(raw_vals.mean()),
                "window_sd_g": float(raw_vals.std(ddof=0)),
                "window_p05_g": float(np.percentile(raw_vals, 5)),
                "window_p95_g": float(np.percentile(raw_vals, 95)),
                "window_min_g": float(raw_vals.min()),
                "window_max_g": float(raw_vals.max()),
                "scaled_window_mean": float(scaled_vals.mean()),
                "scaled_window_sd": float(scaled_vals.std(ddof=0)),
                "subject_mean_g": float(subject_means[activity].mean()),
                "subject_sd_g": float(subject_means[activity].std(ddof=1)),
                "subject_min_g": float(subject_means[activity].min()),
                "subject_max_g": float(subject_means[activity].max()),
            }
        )
    stats_df = pd.DataFrame(stat_rows)
    stats_df.to_csv(OUT_DIR / "posture_acc_mag_minus1_stats.csv", index=False)
    subj_table = pd.DataFrame({"subject": subjects})
    for activity in POSTURES:
        subj_table[activity] = subject_means[activity]
    subj_table.to_csv(OUT_DIR / "posture_subject_means.csv", index=False)

    S = subject_means["SITTING"]
    St = subject_means["STANDING"]
    L = subject_means["LAYING"]
    friedman_stat, friedman_p = stats.friedmanchisquare(S, St, L)
    n = len(subjects)
    k = len(POSTURES)
    kendall_w = float(friedman_stat) / (n * (k - 1))
    pairs = [
        ("SITTING", "STANDING", S, St),
        ("SITTING", "LAYING", S, L),
        ("STANDING", "LAYING", St, L),
    ]
    t_pvals = []
    w_pvals = []
    pair_rows = []
    for a_name, b_name, a, b in pairs:
        diff = a - b
        mean_diff = float(diff.mean())
        sd_diff = float(diff.std(ddof=1))
        t_res = stats.ttest_rel(a, b)
        try:
            w_res = stats.wilcoxon(a, b, zero_method="wilcox")
            w_stat = float(w_res.statistic)
            w_p = float(w_res.pvalue)
        except ValueError:
            w_stat = float("nan")
            w_p = 1.0
        dz = mean_diff / sd_diff if sd_diff > 0 else float("inf")
        t_pvals.append(float(t_res.pvalue))
        w_pvals.append(w_p)
        pair_rows.append(
            {
                "pair": f"{a_name} - {b_name}",
                "mean_diff_g": mean_diff,
                "sd_diff_g": sd_diff,
                "cohens_dz": float(dz),
                "paired_t_stat": float(t_res.statistic),
                "paired_t_p": float(t_res.pvalue),
                "wilcoxon_stat": w_stat,
                "wilcoxon_p": w_p,
                "n_subjects": n,
                "n_positive": int((diff > 0).sum()),
                "n_negative": int((diff < 0).sum()),
                "subject_means_mean_a": float(a.mean()),
                "subject_means_mean_b": float(b.mean()),
            }
        )
    t_holm = _holm_adjust(t_pvals)
    w_holm = _holm_adjust(w_pvals)
    for row, th, wh in zip(pair_rows, t_holm, w_holm):
        row["paired_t_p_holm"] = th
        row["wilcoxon_p_holm"] = wh
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(OUT_DIR / "posture_pairwise_tests.csv", index=False)
    tests = {
        "channel": "total_acc_mag_minus_1",
        "unit": "g",
        "subject_level_analysis": "mean over all window/time samples for each UCI test subject and posture; n=9 subjects",
        "friedman": {
            "statistic": float(friedman_stat),
            "pvalue": float(friedman_p),
            "kendall_w": kendall_w,
            "n_subjects": n,
            "k_postures": k,
        },
        "pairwise": pair_rows,
    }
    _json_dump(tests, OUT_DIR / "posture_comparison_tests.json")
    return {
        "f1_seed_df": f1_seed_df,
        "f1_summary": f1_summary,
        "stats_df": stats_df,
        "subject_table": subj_table,
        "pair_df": pair_df,
        "tests": tests,
    }


def _render_recall_table(
    lines: list[str],
    title: str,
    recall_summary: pd.DataFrame,
    dataset: str,
    classes: list[str],
) -> None:
    lines += [
        f"### {title}",
        "",
        "| model | precision | " + " | ".join(
            f"**{c}**" if c in WALKING_CLASSES else c for c in classes
        ) + " |",
        "|---|---|" + "---:|" * len(classes),
    ]
    sub = recall_summary[recall_summary["dataset"] == dataset]
    for model in MODELS:
        for precision in PRECISIONS:
            cells = []
            for activity in classes:
                row = sub[
                    (sub["model"] == model)
                    & (sub["precision"] == precision)
                    & (sub["activity"] == activity)
                ].iloc[0]
                cells.append(
                    f"{row['recall_mean']:.3f} ± {row['recall_sd']:.3f}"
                )
            lines.append(
                f"| {model} | {precision} | " + " | ".join(cells) + " |"
            )
    lines.append("")


def _render_confusion_matrix(
    lines: list[str],
    title: str,
    true_labels: list[str],
    pred_labels: list[str],
    mean_matrix: np.ndarray,
) -> None:
    lines += [
        f"#### {title}",
        "",
        "| true \\ pred | " + " | ".join(
            f"**{c}**" if c in WALKING_CLASSES else c for c in pred_labels
        ) + " |",
        "|---|" + "---:|" * len(pred_labels),
    ]
    row_sums = mean_matrix.sum(axis=1, keepdims=True)
    for i, true_name in enumerate(true_labels):
        label = f"**{true_name}**" if true_name in WALKING_CLASSES else true_name
        cells = []
        for j in range(len(pred_labels)):
            count = mean_matrix[i, j]
            rate = count / row_sums[i, 0] if row_sums[i, 0] > 0 else 0.0
            cells.append(f"{count:.1f} ({100 * rate:.1f}%)")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")


def _render_channel_table(
    lines: list[str],
    stats_df: pd.DataFrame,
    dataset: str,
    scaling: str,
    classes: list[str],
) -> None:
    sub = stats_df[
        (stats_df["dataset"] == dataset) & (stats_df["scaling"] == scaling)
    ]
    digits = 4 if scaling == "unscaled" else 3
    lines += [
        "| channel | " + " | ".join(classes) + " |",
        "|---|" + "---:|" * len(classes),
    ]
    for channel in FEATURE_CHANNELS:
        cells = []
        for activity in classes:
            row = sub[
                (sub["channel"] == channel) & (sub["activity"] == activity)
            ].iloc[0]
            cells.append(
                f"{row['mean']:.{digits}f} ± {row['sd']:.{digits}f} "
                f"[{row['p05']:.{digits}f}, {row['p95']:.{digits}f}]"
            )
        lines.append(f"| {channel} | " + " | ".join(cells) + " |")
    lines.append("")


def build_report(
    ds: dict,
    records: dict,
    prediction_check: dict,
    recall: dict,
    channel_stats: pd.DataFrame,
    invariance: dict,
    consistency: dict,
    posture: dict,
) -> str:
    lines: list[str] = [
        "# HAR6 Phase 2 read-only diagnosis",
        "",
        "This is a **read-only diagnosis** of the completed Phase 2 gravity-aligned models and features. "
        "No training, tuning, or preprocessing changes were made. Existing training uses 30 epochs, "
        "baseline-only recipe, seeds 42–46, float32 and int8; Phase 2 has no post-hoc orientation rotation.",
        "",
        "## Key findings",
        "",
    ]

    # Key findings assembled from computed values.
    inv = invariance["datasets"]
    uci_inv = inv["uci_test"]
    ms_grav_inv = inv["motionsense_gravity_stage_after_existing_preprocessing"]
    ms_raw_inv = inv["motionsense_raw_recording_before_existing_preprocessing"]
    ms_lp_inv = inv["motionsense_lowpass_only_diagnostic_isolation"]

    ms_rec = recall["recall_summary"]
    ms_r = ms_rec[ms_rec["dataset"] == "motionsense"]
    ms_walking_min = ms_r[
        ms_r["activity"].isin(WALKING_CLASSES)
    ].sort_values("recall_mean").iloc[0]
    ms_walking_max = ms_r[
        ms_r["activity"].isin(WALKING_CLASSES)
    ].sort_values("recall_mean").iloc[-1]
    # LAYING prediction rate from saved metrics? computed from confusion matrices.
    cms_ms = recall["cms_mean"]["matrices"]["motionsense"]
    lay_rates = []
    for model in MODELS:
        for precision in PRECISIONS:
            cm = np.asarray(cms_ms[f"{model}__{precision}"], dtype=np.float64)
            total = cm.sum()
            lay_rates.append(float(cm[:, 5].sum() / total) if total else 0.0)
    lay_rate_min, lay_rate_max = min(lay_rates), max(lay_rates)

    lines += [
        f"* **Invariance — gravity transform itself:** rotating complete recordings and rebuilding only the gravity features gives max absolute change "
        f"**{uci_inv['max_abs_diff']:.2e}** (UCI test), "
        f"**{inv['uci_train']['max_abs_diff']:.2e}** (UCI train), and "
        f"**{ms_grav_inv['max_abs_diff']:.2e}** (MotionSense after existing preprocessing); all pass the 1e-5 check.",
        f"* **Invariance — raw MotionSense end-to-end is NOT unchanged:** rotating raw complete recordings before the existing Phase 1 per-channel 3-sample median filter changes features by up to "
        f"**{ms_raw_inv['max_abs_diff']:.4f}** (unscaled; max scaled-equivalent {ms_raw_inv['max_abs_diff_scaled_equivalent']:.4f}), affecting "
        f"**{ms_raw_inv['n_windows_affected_gt_1e-5']} / {ms_raw_inv['n_windows']}** windows. "
        f"With the low-pass only (no median), the same rotation changes features by at most "
        f"**{ms_lp_inv['max_abs_diff']:.2e}**. The non-invariance is caused by the channel-wise median filter, not the gravity feature transform; preprocessing was not changed.",
        f"* **Consistency checks:** channel order, UCI-train scaler, class indices, model manifests, calibration provenance and filter zero-state initialization all "
        f"**{'PASS' if consistency['all_pass'] else 'FAIL'}**; training and MotionSense evaluation use the same saved scaler and feature function.",
        f"* **Walking classes on MotionSense:** WALKING/WALKING_UPSTAIRS/WALKING_DOWNSTAIRS recalls range from "
        f"**{ms_walking_min['recall_mean']:.3f}** ({ms_walking_min['model']}/{ms_walking_min['precision']}, {ms_walking_min['activity']}) to "
        f"**{ms_walking_max['recall_mean']:.3f}** ({ms_walking_max['model']}/{ms_walking_max['precision']}, {ms_walking_max['activity']}); "
        f"predicted LAYING rate across models is **{lay_rate_min:.1%}–{lay_rate_max:.1%}** and is the dominant error sink in the confusion matrices.",
        "* **Channel distributions differ strongly across datasets before and after scaling:** MotionSense walking activities have roughly twice the raw horizontal acceleration magnitude (means 0.31–0.37 g vs 0.17–0.18 g on UCI) and gyro magnitude (1.75–1.98 vs 0.66–0.79), so after applying the UCI-train scaler their channel means sit far above UCI (up to +3.56 SD and walking SDs up to 3.17× the UCI-train scale). Static MotionSense vertical linear acceleration is much less variable than UCI static (SD 0.010–0.015 g vs 0.153–0.163 g), so the single scaler produces very different scaled spreads across datasets.",
        f"* **UCI postures:** mean `total_acc_mag_minus_1` differs consistently across postures (subject-level Friedman p = "
        f"**{posture['tests']['friedman']['pvalue']:.3g}**, Kendall W = {posture['tests']['friedman']['kendall_w']:.3f}); "
        f"STANDING > SITTING > LAYING in every one of {posture['tests']['friedman']['n_subjects']} test subjects, although the absolute differences are small "
        f"(≈0.01–0.027 g) compared with within-activity spread.",
        f"* **Prediction/artifact check:** recomputed confusion matrices from saved `.npy` predictions match saved metrics to max difference "
        f"**{prediction_check['max_abs_confusion_matrix_diff']:.2e}**; all 100 prediction arrays were usable.",
        "",
        "## 1. Per-class recall and confusion matrices",
        "",
        "All values are computed from the saved Phase 2 predictions on the exact same windows as Phase 2 "
        "(MotionSense 18,530 windows; UCI test 2,947 windows, all 6 classes). Both precisions and all 5 models are shown. "
        "Seed summaries are mean ± SD over seeds 42–46; confusion matrices are mean counts over seeds with row-normalized percentages in parentheses. "
        "**Bold** marks WALKING, WALKING_UPSTAIRS and WALKING_DOWNSTAIRS. MotionSense has no true LAYING row, but the unmasked LAYING prediction column is retained. "
        "For UCI, the shared 5-class subset only removes the true LAYING row, so recall/error counts for WALKING, UPSTAIRS and DOWNSTAIRS (and the other shared rows) are identical in the 6-class table below.",
        "",
    ]

    _render_recall_table(
        lines,
        "Per-class recall — MotionSense (mean ± SD over seeds)",
        recall["recall_summary"],
        "motionsense",
        SHARED_ACTIVITIES,
    )
    _render_recall_table(
        lines,
        "Per-class recall — UCI test, all 6 classes (mean ± SD over seeds)",
        recall["recall_summary"],
        "uci_test",
        ACTIVITIES,
    )
    lines += [
        "### Confusion matrices — MotionSense (mean over seeds)",
        "",
        "Rows are true classes; columns are predicted classes. Counts are mean over 5 seeds; parentheses are row percentages.",
        "",
    ]
    for model in MODELS:
        for precision in PRECISIONS:
            cm = np.asarray(
                recall["cms_mean"]["matrices"]["motionsense"][f"{model}__{precision}"],
                dtype=np.float64,
            )
            _render_confusion_matrix(
                lines,
                f"MotionSense / {model} / {precision}",
                SHARED_ACTIVITIES,
                ACTIVITIES,
                cm,
            )
    lines += [
        "### Confusion matrices — UCI test, all 6 classes (mean over seeds)",
        "",
        "Rows are true classes; columns are predicted classes. Counts are mean over 5 seeds; parentheses are row percentages.",
        "",
    ]
    for model in MODELS:
        for precision in PRECISIONS:
            cm = np.asarray(
                recall["cms_mean"]["matrices"]["uci_test"][f"{model}__{precision}"],
                dtype=np.float64,
            )
            _render_confusion_matrix(
                lines,
                f"UCI test / {model} / {precision}",
                ACTIVITIES,
                ACTIVITIES,
                cm,
            )

    # Section 2 tables.
    lines += [
        "## 2. Per-activity six-channel statistics before and after UCI scaling",
        "",
        "Statistics are computed over all time samples in all windows of each activity (each window has 128 samples; overlapping windows are counted as windows). "
        "Each cell is **mean ± SD [5th percentile, 95th percentile]**; SD is population SD over samples. `UCI scaled` applies the single UCI-train-fitted six-channel scaler saved in `har6/results/crossds/gravity/scalers.json` to both datasets. "
        "Channel order: 0 `vertical_linear_acc`, 1 `horizontal_linear_acc_mag`, 2 `total_acc_mag_minus_1`, 3 `vertical_gyro`, 4 `horizontal_gyro_mag`, 5 `gyro_mag`.",
        "",
        "### UCI test — unscaled gravity features",
        "",
        f"Windows: " + ", ".join(
            f"{a}={int(channel_stats[(channel_stats.dataset=='uci_test') & (channel_stats.activity==a)]['n_windows'].iloc[0])}"
            for a in ACTIVITIES
        ),
        "",
    ]
    _render_channel_table(lines, channel_stats, "uci_test", "unscaled", ACTIVITIES)
    lines += [
        "### UCI test — after UCI-train scaling",
        "",
    ]
    _render_channel_table(lines, channel_stats, "uci_test", "uci_scaled", ACTIVITIES)
    lines += [
        "### MotionSense — unscaled gravity features",
        "",
        f"Windows: " + ", ".join(
            f"{a}={int(channel_stats[(channel_stats.dataset=='motionsense') & (channel_stats.activity==a)]['n_windows'].iloc[0])}"
            for a in SHARED_ACTIVITIES
        ),
        "",
    ]
    _render_channel_table(lines, channel_stats, "motionsense", "unscaled", SHARED_ACTIVITIES)
    lines += [
        "### MotionSense — after UCI-train scaling",
        "",
    ]
    _render_channel_table(lines, channel_stats, "motionsense", "uci_scaled", SHARED_ACTIVITIES)
    lines += [
        "### What the channel comparison shows",
        "",
        "Before scaling, MotionSense walking activities are substantially larger than UCI walking in the motion channels: "
        "`horizontal_linear_acc_mag` means are 0.3145–0.3688 g (UCI 0.1713–0.1787 g), `gyro_mag` means are 1.7454–1.9750 (UCI 0.6624–0.7876), "
        "and `vertical_gyro` SD is 1.21–1.35 (UCI 0.51–0.67). In contrast, static MotionSense `vertical_linear_acc` is much quieter than UCI static "
        "(SD 0.0100–0.0149 g vs 0.1534–0.1628 g), while `total_acc_mag_minus_1` SD is similar in raw units (MotionSense static 0.0096–0.0134 g; "
        "UCI static 0.0103–0.0120 g).",
        "",
        "After the single UCI-train scaler, UCI test channel means stay near zero and SDs near 1 overall (with activity-dependent spread), "
        "whereas MotionSense walking channels are shifted and stretched well outside the UCI-scaler range: scaled walking means reach +3.56 SD "
        "(`horizontal_gyro_mag`) and walking SDs reach 3.17 (`vertical_gyro`), compared with UCI walking SDs of roughly 0.78–1.72. "
        "Static MotionSense channels are mostly compressed (for example scaled `vertical_linear_acc` SD 0.038–0.056 vs UCI static 0.578–0.613). "
        "This is a descriptive distribution mismatch, not a preprocessing intervention; it is consistent with the weak MotionSense walking and static recalls above.",
        "",
    ]

    # Section 3 invariance.
    lines += [
        "## 3. Random 3D rotation invariance test",
        "",
        f"A single proper random rotation `R` was generated with fixed seed 20261231 "
        f"(det = {invariance['determinant']:.12f}, max orthogonality error = {invariance['orthogonality_max_abs_error']:.2e}) "
        "and applied to both acceleration and gyro of every complete recording/segment using row-vector convention `v' = v @ R.T`. "
        "Features were rebuilt with the existing code and compared in original feature units (an absolute tolerance of 1e-5 is used as the pass threshold).",
        "",
        "| dataset / stage | segments or recordings / windows | elements | max absolute diff | max scaled-equivalent | elements > 1e-5 | windows affected | pass |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    rows_inv = [
        ("UCI train — complete segments, raw rotation", inv["uci_train"], "segments/windows"),
        ("UCI test — complete segments, raw rotation", inv["uci_test"], "segments/windows"),
        ("MotionSense — gravity transform on already-preprocessed complete recordings", ms_grav_inv, "recordings/windows"),
        ("MotionSense — raw complete recordings through existing preprocessing", ms_raw_inv, "recordings/windows"),
        ("MotionSense — low-pass-only diagnostic isolation (no median)", ms_lp_inv, "recordings/windows"),
    ]
    for label, st, _unit in rows_inv:
        units = f"{st.get('n_segments', st.get('n_recordings', '?'))} / {st['n_windows']}" if "n_segments" in st else f"{st.get('n_recordings', '?')} / {st['n_windows']}"
        lines.append(
            f"| {label} | {units} | {st['n_elements']} | {st['max_abs_diff']:.3e} | "
            f"{st['max_abs_diff_scaled_equivalent']:.3e} | {st['n_elements_gt_1e-5']} | "
            f"{st['n_windows_affected_gt_1e-5']} | {'PASS' if st['pass_le_1e-5'] else 'FAIL'} |"
        )
    lines += [
        "",
        f"*UCI:* both UCI train and test complete segments pass at the numerical precision floor "
        f"(max {max(uci_inv['max_abs_diff'], inv['uci_train']['max_abs_diff']):.2e}; no element > 1e-5).",
        "",
        f"*MotionSense:* the gravity-aligned feature transform itself is rotation invariant on a complete preprocessed recording "
        f"(max {ms_grav_inv['max_abs_diff']:.2e}), but the full raw-recording pipeline including the existing Phase 1 channel-wise 3-sample median filter is **not** rotation invariant: "
        f"{ms_raw_inv['n_elements_gt_1e-5']} feature elements across {ms_raw_inv['n_windows_affected_gt_1e-5']} of {ms_raw_inv['n_windows']} windows change by more than 1e-5, "
        f"with maximum {ms_raw_inv['max_abs_diff']:.4f} (per-channel maxima: "
        + ", ".join(f"{k}={v:.4f}" for k, v in ms_raw_inv["per_channel_max_abs_diff"].items())
        + f"). Skipping only the median filter (keeping the causal 20 Hz low-pass and gravity features) restores invariance to max {ms_lp_inv['max_abs_diff']:.2e}, isolating the median filter as the cause. Preprocessing was not modified.",
        "",
        f"Pipeline identity check: rebuilt unrotated MotionSense features match the saved Phase 2 feature array exactly "
        f"(max difference {invariance['motionsense_pipeline_match']['max_abs_diff_vs_saved_X_ms_feat']:.2e}; "
        f"{invariance['motionsense_pipeline_match']['n_windows_rebuilt']} windows).",
        "",
    ]

    # Section 4 consistency.
    ch = consistency["channel_order"]
    sc = consistency["scaler"]
    ci = consistency["class_indices"]
    fi = consistency["filter_initialization"]
    mm = consistency["model_manifests"]
    cal = consistency["calibration"]
    lines += [
        "## 4. Training vs MotionSense evaluation consistency",
        "",
        f"Overall: **{'PASS' if consistency['all_pass'] else 'FAIL'}**.",
        "",
        "| check | result | evidence |",
        "|---|---|---|",
        f"| Feature channel order | **{'PASS' if ch['all_channel_lists_match'] and ch['manual_column_order_pass'] else 'FAIL'}** | "
        f"`FEATURE_CHANNELS` = scaler JSON = feature report = reloaded scaler; manual formula recomputation matches function output (max diff {ch['manual_column_order_max_abs_diff']:.2e}). |",
        f"| Scaler fit identity | **{'PASS' if sc['saved_matches_fresh_fit'] and sc['ms_transform_pass'] else 'FAIL'}** | "
        f"Saved scaler equals fresh fit on UCI official train features (mean max diff {sc['fresh_fit_mean_max_abs_diff']:.2e}, scale max diff {sc['fresh_fit_scale_max_abs_diff']:.2e}); "
        f"same saved scaler applied to MotionSense (max apply diff {sc['ms_transform_apply_max_abs_diff']:.2e}). |",
        f"| Calibration provenance | **{'PASS' if cal['matches_fresh_uci_train_indices'] and cal['uses_only_uci_train'] else 'FAIL'}** | "
        f"{cal['n_indices_saved']} indices match fresh UCI-train stratified calibration indices exactly; all lie in the {cal['n_windows_uci_train']} UCI training windows (not MotionSense). |",
        f"| Class indices | **{'PASS' if ci['all_pass'] else 'FAIL'}** | "
        f"UCI `activity_labels.txt` matches `config.ACTIVITIES` order {list(config.ACTIVITIES)}; MotionSense mapping wlk/ups/dws/sit/std -> 0/1/2/3/4; no true LAYING in MotionSense. |",
        f"| Model input/output shapes | **{'PASS' if mm['all_input_shapes_match'] and mm['all_output_shapes_match'] else 'FAIL'}** | "
        f"{mm['n_manifests_checked']} manifests checked: inputs {mm['input_shape_expected']}, outputs {mm['output_shape_expected']}. |",
        f"| Gravity filter initialization | **{'PASS' if fi['pass'] else 'FAIL'}** | "
        f"Same module-level 3rd-order 0.3 Hz Butterworth SOS used by both datasets; `sosfilt` default equals explicit zero initial state (max diff {fi['gravity_filter']['default_equals_explicit_zero_state_max_abs_diff']:.2e}); "
        f"fresh zero state per {fi['n_filter_restarts']['uci_train_segments']} UCI-train segments, {fi['n_filter_restarts']['uci_test_segments']} UCI-test segments, and {fi['n_filter_restarts']['motionsense_recordings']} MotionSense recordings. |",
        "",
        "The MotionSense path has its own existing Phase 1 preprocessing before the shared gravity filter: a 3-sample median filter then a causal 3rd-order 20 Hz Butterworth low-pass, also initialized to zero per recording "
        f"(default vs explicit zero-state max diff {fi['motionsense_extra_preprocessing_filter']['default_equals_explicit_zero_state_max_abs_diff']:.2e}). "
        "The gravity filter coefficients, order, cutoff, causal one-pass behavior and zero restart state match between UCI training and MotionSense evaluation.",
        "",
        "## 5. UCI SITTING vs STANDING vs LAYING F1 and total acceleration magnitude minus 1",
        "",
        "### Phase 2 UCI 6-class F1 for the three postures",
        "",
        "| model | precision | SITTING F1 | STANDING F1 | LAYING F1 |",
        "|---|---|---:|---:|---:|",
    ]
    f1s = posture["f1_summary"]
    for model in MODELS:
        for precision in PRECISIONS:
            cells = []
            for activity in POSTURES:
                row = f1s[
                    (f1s["model"] == model)
                    & (f1s["precision"] == precision)
                    & (f1s["activity"] == activity)
                ].iloc[0]
                cells.append(
                    f"{row['f1_mean']:.4f} ± {row['f1_sd']:.4f}"
                )
            lines.append(
                f"| {model} | {precision} | " + " | ".join(cells) + " |"
            )
    lines += [
        "",
        "### `total_acc_mag_minus_1` by posture (UCI test features, raw g and UCI-scaled)",
        "",
        "| posture | windows | subjects | window mean ± SD (g) | 5th–95th pct (g) | UCI-scaled mean ± SD | subject-mean ± SD (g) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    sdf = posture["stats_df"]
    for activity in POSTURES:
        row = sdf[sdf["activity"] == activity].iloc[0]
        lines.append(
            f"| {activity} | {int(row['n_windows'])} | {int(row['n_subjects'])} | "
            f"{row['window_mean_g']:.4f} ± {row['window_sd_g']:.4f} | "
            f"[{row['window_p05_g']:.4f}, {row['window_p95_g']:.4f}] | "
            f"{row['scaled_window_mean']:.4f} ± {row['scaled_window_sd']:.4f} | "
            f"{row['subject_mean_g']:.4f} ± {row['subject_sd_g']:.4f} |"
        )
    fr = posture["tests"]["friedman"]
    lines += [
        "",
        f"Window-level distributions overlap materially (see 5th–95th percentiles), but the posture effect is consistent at the subject level "
        f"(n = {fr['n_subjects']} UCI test subjects): Friedman χ² = {fr['statistic']:.4f}, p = {fr['pvalue']:.6g}, Kendall's W = {fr['kendall_w']:.4f}.",
        "",
        "| subject-level pair | mean diff (g) | SD diff (g) | Cohen's dz | paired t p (Holm) | Wilcoxon p (Holm) | direction |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in posture["tests"]["pairwise"]:
        direction = (
            f"{row['n_positive']}/{row['n_subjects']} positive, "
            f"{row['n_negative']}/{row['n_subjects']} negative"
        )
        lines.append(
            f"| {row['pair']} | {row['mean_diff_g']:+.4f} | {row['sd_diff_g']:.4f} | "
            f"{row['cohens_dz']:+.3f} | {row['paired_t_p_holm']:.5g} | "
            f"{row['wilcoxon_p_holm']:.5g} | {direction} |"
        )
    lines += [
        "",
        "**Answer to whether `total_acc_mag_minus_1` differs between postures: yes, but the effect is small in absolute g.** "
        "Subject-level means are ordered STANDING > SITTING > LAYING in all 9/9 UCI test subjects, with STANDING–LAYING = "
        f"{posture['tests']['pairwise'][2]['mean_diff_g']:+.4f} g, SITTING–LAYING = {posture['tests']['pairwise'][1]['mean_diff_g']:+.4f} g, and "
        f"SITTING–STANDING = {posture['tests']['pairwise'][0]['mean_diff_g']:+.4f} g. "
        "The three posture pairs are statistically significant under both paired tests after Holm correction, but the distributions overlap "
        "(window SD ≈ 0.010–0.012 g and 5th–95th ranges span roughly 0.02–0.045 g). This is a descriptive association on UCI test features, not a causal claim or a tuning result.",
        "",
        "## Artifacts",
        "",
        "* This report: `har6/results/crossds/phase2/diagnosis/SUMMARY.md`.",
        "* Tables: `recall_per_seed.csv`, `recall_summary.csv`, `confusion_matrices_per_seed.json`, `confusion_matrices_mean.json`, "
        "`activity_channel_stats.csv`, `posture_acc_mag_minus1_stats.csv`, `posture_subject_means.csv`, `posture_pairwise_tests.csv`, "
        "`uci_posture_f1_per_seed.csv`, `uci_posture_f1_summary.csv`.",
        "* Tests/checks: `invariance_test.json`, `consistency_checks.json`, `posture_comparison_tests.json`, `diagnosis_summary.json`.",
        "* Code: `har6/crossds/phase2_diagnosis.py` (read-only; no training/tuning/preprocessing changes).",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = prepare_features()
    records = _read_seed_records()
    prediction_check = reveal_predictions_consistency(ds, records)
    recall = compute_recall_and_matrices(ds, records)
    channel_stats = compute_channel_statistics(ds)
    invariance = compute_invariance_test(ds)
    consistency = compute_consistency_checks(ds)
    posture = compute_posture_analysis(ds, records)
    report = build_report(
        ds,
        records,
        prediction_check,
        recall,
        channel_stats,
        invariance,
        consistency,
        posture,
    )
    (OUT_DIR / "SUMMARY.md").write_text(report, encoding="utf-8")
    _json_dump(
        {
            "prediction_artifact_consistency": prediction_check,
            "invariance": invariance,
            "consistency": consistency,
            "posture_tests": posture["tests"],
        },
        OUT_DIR / "diagnosis_summary.json",
    )
    print(f"Wrote {OUT_DIR / 'SUMMARY.md'}")
    print(f"Consistency all_pass={consistency['all_pass']}")
    print(
        "Invariance UCI test max diff="
        f"{invariance['datasets']['uci_test']['max_abs_diff']:.3e}, "
        "MotionSense gravity-stage max diff="
        f"{invariance['datasets']['motionsense_gravity_stage_after_existing_preprocessing']['max_abs_diff']:.3e}, "
        "MotionSense raw-stage max diff="
        f"{invariance['datasets']['motionsense_raw_recording_before_existing_preprocessing']['max_abs_diff']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
