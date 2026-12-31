"""Read-only preflight checks for the RealWorld 2016 zero-shot test.

This script never invokes a model.  It verifies frozen artifacts, checks
units/labels/timestamps/window counts, computes per-activity channel
statistics, writes ``har6/results/crossds/realworld/preflight/`` and stops.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from .realworld_data import (
    ACC_MPS2_TO_G,
    ACC_STANDARD_GRAVITY,
    ACTIVITY_TO_LABEL,
    EVALUATION_DIR,
    FAMILIES,
    FEATURE_CHANNELS,
    GRAVITY_SCALER_PATH,
    LABEL_TO_ACTIVITY,
    MAX_GAP_MS,
    MODELS,
    POSITIONS,
    PRECISIONS,
    PREFLIGHT_DIR,
    PRIMARY_POSITION,
    PROTOCOL_PATH,
    RAW_CHANNELS,
    RAW_SCALER_PATH,
    REALWORLD_ACTIVITIES,
    REALWORLD_ROOT,
    SAMPLE_PERIOD_MS,
    SECONDARY_POSITION,
    SEEDS,
    load_scalers,
    load_trial_pairs,
    manifest_path,
    preprocess_segment_windows,
    subject_ids,
    synchronize_trial,
    tflite_path,
)
from .preprocess import TRIM_SAMPLES

# These are deliberately broad physical sanity ranges; the actual values are
# printed in full for user review.  They are not tuning thresholds.
ACC_MEAN_MPS2_RANGE = (5.0, 15.0)
GYRO_MEAN_RADS_MAX = 5.0
GYRO_MAX_RADS_MAX = 100.0
TIMESTAMP_MS_RANGE = (1_400_000_000_000, 1_600_000_000_000)
GAP_BIN_SPECS = (
    ("bin_200_500ms", 200, 500),
    ("bin_500_1000ms", 500, 1000),
    ("bin_1000_2000ms", 1000, 2000),
    ("bin_2000_5000ms", 2000, 5000),
    ("bin_gt_5000ms", 5000, None),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _distribution_stats(parts: list[np.ndarray]) -> dict:
    if not parts:
        return {"n": 0}
    values = np.concatenate(parts).astype(np.float64, copy=False)
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=0)),
        "p05": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _fmt_stats(st: dict, digits: int = 4) -> str:
    if st["n"] == 0:
        return "n/a"
    return (
        f"{st['mean']:.{digits}f} ± {st['sd']:.{digits}f} "
        f"[{st['p05']:.{digits}f}, {st['p95']:.{digits}f}]"
    )


def build_freeze_manifest() -> dict:
    tflite_entries = []
    manifest_entries = []
    for family in FAMILIES:
        for model in MODELS:
            for seed in SEEDS:
                for precision in PRECISIONS:
                    path = tflite_path(family, model, seed, precision)
                    mpath = manifest_path(family, model, seed, precision)
                    entry = {
                        "family": family,
                        "model": model,
                        "seed": int(seed),
                        "precision": precision,
                        "path": str(path.relative_to(config.PROJECT_ROOT)),
                        "exists": path.exists(),
                    }
                    if path.exists():
                        entry["size_bytes"] = path.stat().st_size
                        entry["sha256"] = _sha256(path)
                    tflite_entries.append(entry)

                    m_entry = {
                        "family": family,
                        "model": model,
                        "seed": int(seed),
                        "precision": precision,
                        "path": str(mpath.relative_to(config.PROJECT_ROOT)),
                        "exists": mpath.exists(),
                    }
                    if mpath.exists():
                        obj = json.loads(mpath.read_text(encoding="utf-8"))
                        m_entry["input_shapes"] = [
                            d.get("shape") for d in obj.get("inputs", [])
                        ]
                        m_entry["output_shapes"] = [
                            d.get("shape") for d in obj.get("outputs", [])
                        ]
                        m_entry["input_dtypes"] = [
                            d.get("dtype") for d in obj.get("inputs", [])
                        ]
                        m_entry["params"] = obj.get("params")
                        m_entry["sha256"] = _sha256(mpath)
                    manifest_entries.append(m_entry)

    scalers = {}
    for name, path in (
        ("raw_baseline", RAW_SCALER_PATH),
        ("gravity", GRAVITY_SCALER_PATH),
    ):
        entry = {
            "path": str(path.relative_to(config.PROJECT_ROOT)),
            "exists": path.exists(),
        }
        if path.exists():
            entry["sha256"] = _sha256(path)
            obj = json.loads(path.read_text(encoding="utf-8"))
            entry["channels"] = obj.get("channels")
            entry["signal_mean"] = obj.get("signal_mean")
            entry["signal_scale"] = obj.get("signal_scale")
            if "gravity_filter" in obj:
                entry["gravity_filter"] = obj["gravity_filter"]
            if "stats_mean" in obj:
                entry["has_stats_scaler"] = True
        scalers[name] = entry

    tflite_ok = all(e["exists"] for e in tflite_entries)
    manifests_ok = all(
        e["exists"]
        and e.get("input_shapes") == [[1, 128, 6]]
        and e.get("output_shapes") == [[1, 6]]
        for e in manifest_entries
    )
    scalers_ok = all(
        scalers[name]["exists"]
        and scalers[name]["channels"]
        == (list(RAW_CHANNELS) if name == "raw_baseline" else list(FEATURE_CHANNELS))
        for name in scalers
    )
    protocol = {
        "path": str(PROTOCOL_PATH.relative_to(config.PROJECT_ROOT)),
        "exists": PROTOCOL_PATH.exists(),
    }
    if PROTOCOL_PATH.exists():
        protocol["sha256"] = _sha256(PROTOCOL_PATH)
    expected_files = len(FAMILIES) * len(MODELS) * len(SEEDS) * len(PRECISIONS)
    return {
        "n_expected_tflite": expected_files,
        "n_found_tflite": sum(1 for e in tflite_entries if e["exists"]),
        "tflite_all_present": bool(tflite_ok),
        "manifests_all_present_and_shapes_ok": bool(manifests_ok),
        "scalers_channels_ok": bool(scalers_ok),
        "protocol": protocol,
        "tflite": tflite_entries,
        "manifests": manifest_entries,
        "scalers": scalers,
    }


def _channel_stats_rows(
    *,
    position: str,
    activity: str,
    label: int,
    family: str,
    channels: tuple[str, ...],
    parts: list[list[np.ndarray]],
    n_windows: int,
    mean_vec: np.ndarray,
    scale_vec: np.ndarray,
) -> list[dict]:
    rows = []
    for ch_idx, channel in enumerate(channels):
        st = _distribution_stats(parts[ch_idx])
        if st["n"] == 0:
            continue
        mu = float(mean_vec[ch_idx])
        sigma = float(scale_vec[ch_idx])
        for scaling in ("unscaled", "uci_scaled"):
            if scaling == "unscaled":
                out = dict(st)
            else:
                out = {
                    "n": st["n"],
                    "mean": (st["mean"] - mu) / sigma,
                    "sd": st["sd"] / sigma,
                    "p05": (st["p05"] - mu) / sigma,
                    "p95": (st["p95"] - mu) / sigma,
                    "min": (st["min"] - mu) / sigma,
                    "max": (st["max"] - mu) / sigma,
                }
            rows.append(
                {
                    "position": position,
                    "family": family,
                    "activity": activity,
                    "label": int(label),
                    "scaling": scaling,
                    "channel_index": ch_idx,
                    "channel": channel,
                    "n_windows": int(n_windows),
                    "n_samples": int(out["n"]),
                    "mean": out["mean"],
                    "sd": out["sd"],
                    "p05": out["p05"],
                    "p95": out["p95"],
                    "min": out["min"],
                    "max": out["max"],
                }
            )
    return rows


def run_preflight() -> int:
    if EVALUATION_DIR.exists() and any(EVALUATION_DIR.iterdir()):
        raise RuntimeError(
            "Evaluation output already exists; preflight is only valid before "
            "any RealWorld predictions/evaluation."
        )
    PREFLIGHT_DIR.mkdir(parents=True, exist_ok=True)

    freeze = build_freeze_manifest()
    (PREFLIGHT_DIR / "freeze_manifest.json").write_text(
        json.dumps(freeze, indent=2), encoding="utf-8"
    )

    raw_scaler, gravity_scaler = load_scalers()
    subjects = subject_ids()
    expected_subjects = list(range(1, 16))

    units_rows: list[dict] = []
    window_rows: list[dict] = []
    subject_activity_rows: list[dict] = []
    segment_rows: list[dict] = []
    channel_rows: list[dict] = []
    gap_rows: list[dict] = []
    position_diag: dict[str, dict] = {}
    activity_diag: dict[str, dict] = {}

    for position in POSITIONS:
        pos_agg = {
            "n_trials": 0,
            "raw_acc_samples": 0,
            "raw_gyr_samples": 0,
            "duplicate_acc_timestamps": 0,
            "duplicate_gyr_timestamps": 0,
            "out_of_order_acc_timestamps": 0,
            "out_of_order_gyr_timestamps": 0,
            "acc_intervals": 0,
            "gyr_intervals": 0,
            "acc_gaps_gt_200ms": 0,
            "gyr_gaps_gt_200ms": 0,
            "common_segments": 0,
            "short_segments_without_windows": 0,
            "retained_segments": 0,
            "synchronized_samples": 0,
            "windows": 0,
            "min_raw_timestamp_ms": None,
            "max_raw_timestamp_ms": None,
        }
        for activity in REALWORLD_ACTIVITIES:
            label = ACTIVITY_TO_LABEL[activity]
            raw_parts: list[list[np.ndarray]] = [[] for _ in range(6)]
            gravity_parts: list[list[np.ndarray]] = [[] for _ in range(6)]
            acc_norm_parts: list[np.ndarray] = []
            gyro_norm_parts: list[np.ndarray] = []
            acc_axis_sum = np.zeros(3, dtype=np.float64)
            gyro_axis_sum = np.zeros(3, dtype=np.float64)
            n_axis_samples = 0
            act_agg = {
                "position": position,
                "activity": activity,
                "label": label,
                "n_trials": 0,
                "n_subjects": 0,
                "raw_acc_samples": 0,
                "raw_gyr_samples": 0,
                "duplicate_acc_timestamps": 0,
                "duplicate_gyr_timestamps": 0,
                "out_of_order_acc_timestamps": 0,
                "out_of_order_gyr_timestamps": 0,
                "acc_intervals": 0,
                "gyr_intervals": 0,
                "acc_gaps_gt_200ms": 0,
                "gyr_gaps_gt_200ms": 0,
                "common_segments": 0,
                "short_segments_without_windows": 0,
                "retained_segments": 0,
                "synchronized_samples": 0,
                "windows": 0,
                "min_raw_timestamp_ms": None,
                "max_raw_timestamp_ms": None,
            }
            for subject in subjects:
                pairs = load_trial_pairs(subject, activity, position)
                subject_trials = 0
                subject_segments = 0
                subject_short = 0
                subject_windows = 0
                for trial, acc_frame, gyro_frame in pairs:
                    acc_label = (
                        f"proband{subject}/{activity}/{position}/"
                        f"trial{trial}/acc"
                    )
                    gyro_label = (
                        f"proband{subject}/{activity}/{position}/"
                        f"trial{trial}/gyr"
                    )
                    segments, meta = synchronize_trial(
                        acc_frame,
                        gyro_frame,
                        subject,
                        activity,
                        position,
                        trial,
                        acc_label,
                        gyro_label,
                    )
                    sync = meta["sync"]
                    a_st = sync["acc"]
                    g_st = sync["gyr"]
                    for source_key, source_name in (
                        ("acc_gap_durations_ms", "acc"),
                        ("gyr_gap_durations_ms", "gyr"),
                        ("common_gap_durations_ms", "common_sync"),
                    ):
                        for duration_ms in sync[source_key]:
                            gap_rows.append(
                                {
                                    "position": position,
                                    "subject": int(subject),
                                    "activity": activity,
                                    "label": int(label),
                                    "trial": int(trial),
                                    "source": source_name,
                                    "duration_ms": int(duration_ms),
                                }
                            )
                    subject_trials += 1
                    act_agg["n_trials"] += 1
                    pos_agg["n_trials"] += 1
                    for agg in (act_agg, pos_agg):
                        agg["raw_acc_samples"] += a_st["n_raw_samples"]
                        agg["raw_gyr_samples"] += g_st["n_raw_samples"]
                        agg["duplicate_acc_timestamps"] += a_st[
                            "duplicate_timestamps"
                        ]
                        agg["duplicate_gyr_timestamps"] += g_st[
                            "duplicate_timestamps"
                        ]
                        agg["out_of_order_acc_timestamps"] += a_st[
                            "out_of_order_timestamps"
                        ]
                        agg["out_of_order_gyr_timestamps"] += g_st[
                            "out_of_order_timestamps"
                        ]
                        agg["acc_intervals"] += sync["acc_intervals"]
                        agg["gyr_intervals"] += sync["gyr_intervals"]
                        agg["acc_gaps_gt_200ms"] += sync[
                            "acc_gaps_gt_200ms"
                        ]
                        agg["gyr_gaps_gt_200ms"] += sync[
                            "gyr_gaps_gt_200ms"
                        ]
                        agg["common_segments"] += sync["common_segments"]
                        agg["synchronized_samples"] += sync[
                            "synchronized_samples"
                        ]
                        lo_t = min(
                            a_st["first_time_ms"], g_st["first_time_ms"]
                        )
                        hi_t = max(
                            a_st["last_time_ms"], g_st["last_time_ms"]
                        )
                        if agg["min_raw_timestamp_ms"] is None:
                            agg["min_raw_timestamp_ms"] = lo_t
                            agg["max_raw_timestamp_ms"] = hi_t
                        else:
                            agg["min_raw_timestamp_ms"] = min(
                                agg["min_raw_timestamp_ms"], lo_t
                            )
                            agg["max_raw_timestamp_ms"] = max(
                                agg["max_raw_timestamp_ms"], hi_t
                            )

                    for seg in segments:
                        subject_segments += 1
                        acc_norm_mps2 = np.linalg.norm(
                            seg.acc_mps2, axis=1
                        ).astype(np.float32)
                        gyr_norm_rads = np.linalg.norm(
                            seg.gyro_rads, axis=1
                        ).astype(np.float32)
                        acc_norm_parts.append(acc_norm_mps2)
                        gyro_norm_parts.append(gyr_norm_rads)
                        acc_axis_sum += seg.acc_mps2.sum(axis=0)
                        gyro_axis_sum += seg.gyro_rads.sum(axis=0)
                        n_axis_samples += seg.n_samples

                        raw_w, grav_w = preprocess_segment_windows(seg)
                        n_windows = int(raw_w.shape[0])
                        if n_windows == 0:
                            subject_short += 1
                        else:
                            subject_windows += n_windows
                            for ch in range(6):
                                raw_parts[ch].append(
                                    raw_w[:, :, ch]
                                    .reshape(-1)
                                    .astype(np.float32, copy=True)
                                )
                                gravity_parts[ch].append(
                                    grav_w[:, :, ch]
                                    .reshape(-1)
                                    .astype(np.float32, copy=True)
                                )
                        analyzed_samples = int(
                            seg.n_samples
                            - seg.trim_start_samples
                            - seg.trim_end_samples
                        )
                        segment_rows.append(
                            {
                                "position": position,
                                "subject": int(subject),
                                "activity": activity,
                                "label": int(label),
                                "trial": int(trial),
                                "segment_index": int(seg.segment_index),
                                "t_start_ms": int(seg.t_start_ms),
                                "t_end_ms": int(seg.t_end_ms),
                                "duration_s": float(seg.n_samples / 50.0),
                                "n_samples_50hz": int(seg.n_samples),
                                "trim_start_samples": int(
                                    seg.trim_start_samples
                                ),
                                "trim_end_samples": int(
                                    seg.trim_end_samples
                                ),
                                "analyzed_samples": analyzed_samples,
                                "n_windows": n_windows,
                            }
                        )
                act_agg["n_subjects"] += 1
                act_agg["short_segments_without_windows"] += subject_short
                act_agg["retained_segments"] += (
                    subject_segments - subject_short
                )
                act_agg["windows"] += subject_windows
                pos_agg["short_segments_without_windows"] += subject_short
                pos_agg["retained_segments"] += (
                    subject_segments - subject_short
                )
                pos_agg["windows"] += subject_windows
                subject_activity_rows.append(
                    {
                        "position": position,
                        "subject": int(subject),
                        "activity": activity,
                        "label": int(label),
                        "n_trials": subject_trials,
                        "n_segments": subject_segments,
                        "n_short_segments": subject_short,
                        "n_windows": subject_windows,
                    }
                )

            # Units / synchronized-signal statistics.
            def _unit_stats(parts: list[np.ndarray]) -> dict:
                return _distribution_stats(parts)

            acc_st = _unit_stats(acc_norm_parts)
            gyr_st = _unit_stats(gyro_norm_parts)
            units_rows.append(
                {
                    "position": position,
                    "activity": activity,
                    "label": int(label),
                    "n_subjects": int(act_agg["n_subjects"]),
                    "n_trials": int(act_agg["n_trials"]),
                    "n_synchronized_samples": int(act_agg["synchronized_samples"]),
                    "acc_norm_mps2_mean": acc_st["mean"],
                    "acc_norm_mps2_sd": acc_st["sd"],
                    "acc_norm_mps2_p05": acc_st["p05"],
                    "acc_norm_mps2_p95": acc_st["p95"],
                    "acc_norm_mps2_min": acc_st["min"],
                    "acc_norm_mps2_max": acc_st["max"],
                    "acc_norm_g_mean": acc_st["mean"] * ACC_MPS2_TO_G,
                    "acc_norm_g_sd": acc_st["sd"] * ACC_MPS2_TO_G,
                    "acc_norm_g_p05": acc_st["p05"] * ACC_MPS2_TO_G,
                    "acc_norm_g_p95": acc_st["p95"] * ACC_MPS2_TO_G,
                    "gyro_norm_rads_mean": gyr_st["mean"],
                    "gyro_norm_rads_sd": gyr_st["sd"],
                    "gyro_norm_rads_p05": gyr_st["p05"],
                    "gyro_norm_rads_p95": gyr_st["p95"],
                    "gyro_norm_rads_min": gyr_st["min"],
                    "gyro_norm_rads_max": gyr_st["max"],
                    "acc_axis_mean_mps2_x": float(acc_axis_sum[0] / n_axis_samples),
                    "acc_axis_mean_mps2_y": float(acc_axis_sum[1] / n_axis_samples),
                    "acc_axis_mean_mps2_z": float(acc_axis_sum[2] / n_axis_samples),
                    "gyro_axis_mean_rads_x": float(gyro_axis_sum[0] / n_axis_samples),
                    "gyro_axis_mean_rads_y": float(gyro_axis_sum[1] / n_axis_samples),
                    "gyro_axis_mean_rads_z": float(gyro_axis_sum[2] / n_axis_samples),
                }
            )

            n_windows_act = int(act_agg["windows"])
            channel_rows.extend(
                _channel_stats_rows(
                    position=position,
                    activity=activity,
                    label=label,
                    family="raw_baseline",
                    channels=RAW_CHANNELS,
                    parts=raw_parts,
                    n_windows=n_windows_act,
                    mean_vec=raw_scaler.signal_mean,
                    scale_vec=raw_scaler.signal_scale,
                )
            )
            channel_rows.extend(
                _channel_stats_rows(
                    position=position,
                    activity=activity,
                    label=label,
                    family="gravity",
                    channels=FEATURE_CHANNELS,
                    parts=gravity_parts,
                    n_windows=n_windows_act,
                    mean_vec=gravity_scaler.signal_mean,
                    scale_vec=gravity_scaler.signal_scale,
                )
            )
            window_rows.append(act_agg)
            activity_diag[f"{position}/{activity}"] = act_agg
        position_diag[position] = pos_agg

    units_df = pd.DataFrame(units_rows)
    window_df = pd.DataFrame(window_rows)
    subject_activity_df = pd.DataFrame(subject_activity_rows)
    segment_df = pd.DataFrame(segment_rows)
    channel_df = pd.DataFrame(channel_rows)
    gap_df = pd.DataFrame(
        gap_rows,
        columns=[
            "position",
            "subject",
            "activity",
            "label",
            "trial",
            "source",
            "duration_ms",
        ],
    )

    gap_summary_rows = []
    for position in POSITIONS:
        for source in ("acc", "gyr", "common_sync"):
            vals = gap_df[
                (gap_df["position"] == position)
                & (gap_df["source"] == source)
            ]["duration_ms"].to_numpy(dtype=np.float64)
            row = {
                "position": position,
                "source": source,
                "n": int(len(vals)),
            }
            if len(vals):
                row.update(
                    {
                        "mean_ms": float(vals.mean()),
                        "min_ms": float(vals.min()),
                        "p25_ms": float(np.percentile(vals, 25)),
                        "median_ms": float(np.percentile(vals, 50)),
                        "p75_ms": float(np.percentile(vals, 75)),
                        "p95_ms": float(np.percentile(vals, 95)),
                        "max_ms": float(vals.max()),
                    }
                )
            else:
                row.update(
                    {
                        "mean_ms": 0.0,
                        "min_ms": 0.0,
                        "p25_ms": 0.0,
                        "median_ms": 0.0,
                        "p75_ms": 0.0,
                        "p95_ms": 0.0,
                        "max_ms": 0.0,
                    }
                )
            for label, lo, hi in GAP_BIN_SPECS:
                if hi is None:
                    count = int(np.sum(vals > lo))
                else:
                    count = int(np.sum((vals > lo) & (vals <= hi)))
                row[label] = count
            gap_summary_rows.append(row)
    gap_summary_df = pd.DataFrame(gap_summary_rows)

    units_df.to_csv(PREFLIGHT_DIR / "units_summary.csv", index=False)
    window_df.to_csv(PREFLIGHT_DIR / "window_counts.csv", index=False)
    subject_activity_df.to_csv(
        PREFLIGHT_DIR / "window_counts_by_subject_activity.csv", index=False
    )
    segment_df.to_csv(PREFLIGHT_DIR / "segment_summary.csv", index=False)
    channel_df.to_csv(PREFLIGHT_DIR / "channel_stats.csv", index=False)
    gap_df.to_csv(PREFLIGHT_DIR / "gap_durations.csv", index=False)
    gap_summary_df.to_csv(
        PREFLIGHT_DIR / "gap_duration_summary.csv", index=False
    )

    # Hard/provisional checks for the gate.
    mapping_ok = all(
        ACTIVITY_TO_LABEL[name] == idx
        for idx, name in enumerate(REALWORLD_ACTIVITIES)
    ) and list(LABEL_TO_ACTIVITY) == list(config.ACTIVITIES)
    subjects_ok = subjects == expected_subjects
    every_cell_windows_ok = bool(
        len(window_df) == len(POSITIONS) * len(REALWORLD_ACTIVITIES)
        and (window_df["windows"] > 0).all()
        and (subject_activity_df["n_windows"] > 0).all()
    )
    all_six_labels = sorted(
        int(v) for v in set(window_df["label"].tolist())
    ) == [0, 1, 2, 3, 4, 5]
    units_acc_ok = bool(
        ((units_df["acc_norm_mps2_mean"] >= ACC_MEAN_MPS2_RANGE[0])
         & (units_df["acc_norm_mps2_mean"] <= ACC_MEAN_MPS2_RANGE[1])).all()
        and ((units_df["acc_norm_g_mean"] >= ACC_MEAN_MPS2_RANGE[0] / ACC_STANDARD_GRAVITY)
             & (units_df["acc_norm_g_mean"] <= ACC_MEAN_MPS2_RANGE[1] / ACC_STANDARD_GRAVITY)).all()
    )
    units_gyro_ok = bool(
        (units_df["gyro_norm_rads_mean"] <= GYRO_MEAN_RADS_MAX).all()
        and (units_df["gyro_norm_rads_max"] <= GYRO_MAX_RADS_MAX).all()
    )
    timestamps_ok = bool(
        all(
            p["min_raw_timestamp_ms"] is not None
            and TIMESTAMP_MS_RANGE[0] <= p["min_raw_timestamp_ms"] <= TIMESTAMP_MS_RANGE[1]
            and TIMESTAMP_MS_RANGE[0] <= p["max_raw_timestamp_ms"] <= TIMESTAMP_MS_RANGE[1]
            for p in position_diag.values()
        )
    )
    no_duplicate_out_of_order = bool(
        all(
            p["duplicate_acc_timestamps"] == 0
            and p["duplicate_gyr_timestamps"] == 0
            and p["out_of_order_acc_timestamps"] == 0
            and p["out_of_order_gyr_timestamps"] == 0
            for p in position_diag.values()
        )
    )
    gap_diagnostics_ok = bool(
        len(gap_summary_df) == len(POSITIONS) * 3
        and (gap_summary_df["n"] > 0).all()
    )
    # Duplicate/out-of-order are handled by the loader; report them rather than
    # treating their presence as a failure.
    checks = {
        "artifacts_tflite_all_present": freeze["tflite_all_present"],
        "artifacts_manifests_shapes_ok": freeze["manifests_all_present_and_shapes_ok"],
        "scalers_channels_ok": freeze["scalers_channels_ok"],
        "subjects_1_to_15_present": subjects_ok,
        "all_positions_activities_have_windows": every_cell_windows_ok,
        "all_six_labels_present": all_six_labels,
        "label_mapping_matches_config": mapping_ok,
        "units_acc_mps2_and_g_plausible": units_acc_ok,
        "units_gyro_rads_plausible": units_gyro_ok,
        "timestamps_ms_plausible": timestamps_ok,
        "gap_duration_diagnostics_present": gap_diagnostics_ok,
    }
    gate_passed = bool(all(checks.values()))
    preflight = {
        "protocol": str(PROTOCOL_PATH.relative_to(config.PROJECT_ROOT)),
        "realworld_root": str(REALWORLD_ROOT.relative_to(config.PROJECT_ROOT)),
        "subjects_found": subjects,
        "positions": {PRIMARY_POSITION: "primary", SECONDARY_POSITION: "secondary"},
        "activities": list(REALWORLD_ACTIVITIES),
        "activity_label_map": dict(ACTIVITY_TO_LABEL),
        "observations": {
            "duplicate_and_out_of_order_timestamps_present": not no_duplicate_out_of_order,
            "note": "Duplicates are averaged and out-of-order samples sorted per protocol.",
            "acc_mean_plausible_range_mps2": list(ACC_MEAN_MPS2_RANGE),
            "gyro_mean_max_plausible_rads": GYRO_MEAN_RADS_MAX,
            "gyro_sample_max_plausible_rads": GYRO_MAX_RADS_MAX,
        },
        "checks": {k: bool(v) for k, v in checks.items()},
        "gate_passed": gate_passed,
        "positions_diagnostics": position_diag,
        "activity_diagnostics": activity_diag,
        "gap_duration_summary": json.loads(
            gap_summary_df.to_json(orient="records")
        ),
        "gap_duration_definition": (
            "consecutive-sample timestamp difference in ms, split when >200 ms; "
            "common_sync gaps are between consecutive common-grid segments"
        ),
        "amendment": {
            "id": 1,
            "recorded_before_any_prediction": True,
            "trim_rule": (
                "2 s only at start and end of each original paired trial "
                "timeline; not at internal gap boundaries"
            ),
            "filters_reset_per_segment": True,
            "discard_segments_shorter_than_128_after_trim": True,
        },
        "preprocessing": {
            "sampling_rate_hz": 50.0,
            "sample_period_ms": SAMPLE_PERIOD_MS,
            "max_gap_ms": MAX_GAP_MS,
            "gap_rule": "split when timestamp difference > 0.2 s",
            "acc_conversion": f"m/s^2 / {ACC_STANDARD_GRAVITY} -> g",
            "gyro_units": "rad/s unchanged",
            "ios_sign_flip": False,
            "trim_samples_each_trial_end": TRIM_SAMPLES,
            "trim_rule": (
                "2 s only at start/end of original paired trial timeline; "
                "not at internal gap splits"
            ),
            "trim_applied_per_segment": False,
            "filter_reset_per_segment": True,
            "window_length": 128,
            "window_step": 64,
            "median_filter": "3-sample per-channel median, mode=nearest",
            "lowpass": "causal 3rd-order Butterworth 20 Hz, sosfilt zero state",
            "gravity_filter": "causal 3rd-order Butterworth 0.3 Hz, sosfilt zero state",
        },
        "model_freeze": {
            "n_tflite_expected": freeze["n_expected_tflite"],
            "n_tflite_found": freeze["n_found_tflite"],
            "tflite_all_present": freeze["tflite_all_present"],
        },
    }
    (PREFLIGHT_DIR / "preflight.json").write_text(
        json.dumps(preflight, indent=2), encoding="utf-8"
    )

    # Markdown report.
    lines: list[str] = [
        "# RealWorld 2016 preflight — NO PREDICTIONS RUN",
        "",
        "**Status:** preflight only. No TFLite model was invoked. "
        "This report is the mandatory stop before evaluation; evaluation "
        "requires explicit user approval after reviewing these numbers.",
        "",
        f"Protocol: `{PROTOCOL_PATH.relative_to(config.PROJECT_ROOT)}` "
        f"(SHA-256 `{freeze['protocol'].get('sha256', 'missing')}`).",
        "Amendment 1 applied before any prediction: trim 2 s only at the start "
        "and end of each original paired trial recording, not at internal gap "
        "splits; filters reset per segment and segments shorter than 128 "
        "samples after trial-boundary trimming are discarded.",
        "",
        "## Gate summary",
        "",
        f"**Overall preflight gate: {'PASS' if gate_passed else 'FAIL'}**",
        "",
        "| check | result |",
        "|---|---|",
    ]
    for key, value in checks.items():
        lines.append(f"| {key} | **{'PASS' if value else 'FAIL'}** |")
    lines += [
        "",
        f"Frozen model artifacts: **{freeze['n_found_tflite']} / "
        f"{freeze['n_expected_tflite']}** TFLite files present; "
        f"manifests/shapes ok = **{freeze['manifests_all_present_and_shapes_ok']}**; "
        f"scaler channels ok = **{freeze['scalers_channels_ok']}**. "
        "SHA-256 hashes for every model, manifest, scaler and protocol are in "
        "`freeze_manifest.json`.",
        "",
        "## 1. Data scope and label mapping",
        "",
        f"* Subjects found ({len(subjects)}): "
        + ", ".join(f"proband{s}" for s in subjects),
        f"* Root: `{REALWORLD_ROOT.relative_to(config.PROJECT_ROOT)}`",
        f"* Primary position: **{PRIMARY_POSITION}**; secondary position: "
        f"**{SECONDARY_POSITION}** (evaluated separately, never pooled).",
        "* Excluded activities: `jumping`, `running`. "
        "Excluded sensors: `gps`, `mag`, `lig`, `mic`, `sqlite`.",
        "* Acceleration signs are unchanged (no iOS sign flip); conversion is "
        f"`acc_mps2 / {ACC_STANDARD_GRAVITY}` -> g. Gyro remains rad/s.",
        "",
        "| RealWorld activity | class index | HAR6 label |",
        "|---|---:|---|",
    ]
    for activity in REALWORLD_ACTIVITIES:
        idx = ACTIVITY_TO_LABEL[activity]
        lines.append(f"| {activity} | {idx} | {LABEL_TO_ACTIVITY[idx]} |")
    lines += [
        "",
        "## 2. Units and timestamp checks",
        "",
        "Values below are on the synchronized 50 Hz streams **before** the "
        "median/low-pass/gravity filters and before trimming. "
        "`acc norm` is the three-axis vector magnitude in m/s^2 (and converted "
        "g); `gyro norm` is in rad/s. Percentiles are over synchronized "
        "samples. Expected stationary acceleration magnitude is ~9.81 m/s^2 "
        "(~1 g).",
        "",
        "| position | activity | sync samples | acc norm mean ± SD (m/s^2) | "
        "acc norm mean (g) | acc p5–p95 (g) | gyro norm mean ± SD (rad/s) | "
        "gyro p95 (rad/s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in units_df.iterrows():
        lines.append(
            f"| {row['position']} | {row['activity']} | "
            f"{int(row['n_synchronized_samples'])} | "
            f"{row['acc_norm_mps2_mean']:.4f} ± {row['acc_norm_mps2_sd']:.4f} | "
            f"{row['acc_norm_g_mean']:.4f} | "
            f"[{row['acc_norm_g_p05']:.4f}, {row['acc_norm_g_p95']:.4f}] | "
            f"{row['gyro_norm_rads_mean']:.4f} ± {row['gyro_norm_rads_sd']:.4f} | "
            f"{row['gyro_norm_rads_p95']:.4f} |"
        )
    lines += [
        "",
        "### Timestamp / synchronization diagnostics",
        "",
        "| position | trials | raw acc/gyr samples | duplicate acc/gyr times | "
        "out-of-order acc/gyr | acc/gyr gaps >0.2 s | common segments | "
        "short segments (no windows) | retained segments | synchronized samples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for position in POSITIONS:
        p = position_diag[position]
        lines.append(
            f"| {position} | {p['n_trials']} | "
            f"{p['raw_acc_samples']}/{p['raw_gyr_samples']} | "
            f"{p['duplicate_acc_timestamps']}/{p['duplicate_gyr_timestamps']} | "
            f"{p['out_of_order_acc_timestamps']}/{p['out_of_order_gyr_timestamps']} | "
            f"{p['acc_gaps_gt_200ms']}/{p['gyr_gaps_gt_200ms']} | "
            f"{p['common_segments']} | {p['short_segments_without_windows']} | "
            f"{p['retained_segments']} | {p['synchronized_samples']} |"
        )
    lines += [
        "",
        "Gap rule: split each sensor stream when the timestamp difference is "
        "strictly greater than 0.2 s (200 ms), intersect valid intervals, "
        "then resample both sensors on a common 50 Hz grid by linear "
        "interpolation. Duplicate timestamps are averaged; out-of-order rows "
        "are sorted before synchronization.",
        "",
        "### Gap-duration distribution (>0.2 s)",
        "",
        "Gap duration is the consecutive-sample timestamp difference in "
        "milliseconds. `acc` and `gyr` are raw sensor gaps; `common_sync` is "
        "the timestamp difference between consecutive common-grid segments. "
        "Bins are left-open/right-closed in seconds except the final >5 s "
        "bin.",
        "",
        "| position | source | n | min ms | p25 ms | median ms | p75 ms | "
        "p95 ms | max ms | 0.2–0.5 s | 0.5–1 s | 1–2 s | 2–5 s | >5 s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for position in POSITIONS:
        for source in ("acc", "gyr", "common_sync"):
            row = gap_summary_df[
                (gap_summary_df["position"] == position)
                & (gap_summary_df["source"] == source)
            ].iloc[0]
            lines.append(
                f"| {position} | {source} | {int(row['n'])} | "
                f"{row['min_ms']:.1f} | {row['p25_ms']:.1f} | "
                f"{row['median_ms']:.1f} | {row['p75_ms']:.1f} | "
                f"{row['p95_ms']:.1f} | {row['max_ms']:.1f} | "
                f"{int(row['bin_200_500ms'])} | "
                f"{int(row['bin_500_1000ms'])} | "
                f"{int(row['bin_1000_2000ms'])} | "
                f"{int(row['bin_2000_5000ms'])} | "
                f"{int(row['bin_gt_5000ms'])} |"
            )
    lines += [
        "",
        "## 3. Window counts",
        "",
        "Preprocessing per gap-split segment (filters reset per segment): "
        "3-sample median + causal 20 Hz Butterworth -> (gravity filter/features "
        "for Phase 2) -> apply 2 s trim only at the start/end of the original "
        "paired trial timeline (not internal gap boundaries, Amendment 1) -> "
        "128-sample windows, step 64. Segments with fewer than 128 samples "
        "remaining after trial-boundary trimming are discarded (no windows).",
        "",
        "| position | activity | label | subjects | trials | common segments | "
        "discarded/no-window | retained segments | windows |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in window_df.iterrows():
        lines.append(
            f"| {row['position']} | {row['activity']} | {int(row['label'])} | "
            f"{int(row['n_subjects'])} | {int(row['n_trials'])} | "
            f"{int(row['common_segments'])} | "
            f"{int(row['short_segments_without_windows'])} | "
            f"{int(row['retained_segments'])} | {int(row['windows'])} |"
        )
    total_by_pos = subject_activity_df.groupby(["position", "subject"])["n_windows"].sum()
    lines += [
        "",
        "### Windows by subject and position",
        "",
        "| subject | waist windows | thigh windows |",
        "|---|---:|---:|",
    ]
    for subject in subjects:
        row_vals = []
        for position in POSITIONS:
            row_vals.append(int(total_by_pos.get((position, subject), 0)))
        lines.append(f"| proband{subject} | {row_vals[0]} | {row_vals[1]} |")
    lines += [
        "",
        "Full per-subject/per-activity window counts are in "
        "`window_counts_by_subject_activity.csv`; per-segment counts and "
        "trial-boundary trim amounts are in `segment_summary.csv`.",
        "",
        "## 4. Per-activity six-channel statistics",
        "",
        "Each cell is **mean ± SD [5th percentile, 95th percentile]** over all "
        "128-sample window time samples of that activity (population SD). "
        "`raw_baseline` uses the six preprocessed raw channels; `gravity` uses "
        "the six Phase 2 gravity features. Unscaled tables are shown here; "
        "`uci_scaled` versions use the frozen UCI scalers with no refit and "
        "are included in the tables below and in `channel_stats.csv`.",
        "",
    ]

    def render_channel_table(
        position: str, family: str, scaling: str, title: str
    ) -> None:
        lines.extend([f"### {title}", ""])
        sub = channel_df[
            (channel_df["position"] == position)
            & (channel_df["family"] == family)
            & (channel_df["scaling"] == scaling)
        ]
        channels = (
            list(RAW_CHANNELS)
            if family == "raw_baseline"
            else list(FEATURE_CHANNELS)
        )
        digits = 4
        lines.append(
            "| channel | " + " | ".join(REALWORLD_ACTIVITIES) + " |"
        )
        lines.append("|---|" + "---:|" * len(REALWORLD_ACTIVITIES))
        for channel in channels:
            cells = []
            for activity in REALWORLD_ACTIVITIES:
                row = sub[
                    (sub["channel"] == channel)
                    & (sub["activity"] == activity)
                ].iloc[0]
                cells.append(
                    f"{row['mean']:.{digits}f} ± {row['sd']:.{digits}f} "
                    f"[{row['p05']:.{digits}f}, {row['p95']:.{digits}f}]"
                )
            lines.append(f"| {channel} | " + " | ".join(cells) + " |")
        lines.append("")

    for position in POSITIONS:
        role = "primary" if position == PRIMARY_POSITION else "secondary"
        render_channel_table(
            position,
            "raw_baseline",
            "unscaled",
            f"Raw-channel baseline inputs — {position} ({role}), unscaled",
        )
        render_channel_table(
            position,
            "raw_baseline",
            "uci_scaled",
            f"Raw-channel baseline inputs — {position} ({role}), UCI-scaled",
        )
        render_channel_table(
            position,
            "gravity",
            "unscaled",
            f"Phase 2 gravity features — {position} ({role}), unscaled",
        )
        render_channel_table(
            position,
            "gravity",
            "uci_scaled",
            f"Phase 2 gravity features — {position} ({role}), UCI-scaled",
        )

    lines += [
        "## 5. Artifacts written",
        "",
        "* `PREFLIGHT.md` — this report (stop point; no predictions).",
        "* `preflight.json` — full checks and diagnostics.",
        "* `freeze_manifest.json` — SHA-256 hashes and manifest checks for "
        "100 TFLite models, model manifests, scalers and protocol.",
        "* `units_summary.csv`, `window_counts.csv`, "
        "`window_counts_by_subject_activity.csv`, `segment_summary.csv`, "
        "`channel_stats.csv`, `gap_durations.csv`, "
        "`gap_duration_summary.csv`.",
        "",
        "**Next step:** wait for explicit user approval. Do not run "
        "evaluation or invoke any model until approved.",
        "",
    ]
    (PREFLIGHT_DIR / "PREFLIGHT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print(f"Wrote {PREFLIGHT_DIR / 'PREFLIGHT.md'}")
    print(f"Gate passed: {gate_passed}")
    print("No model predictions were run.")
    for position in POSITIONS:
        p = position_diag[position]
        print(
            f"{position}: trials={p['n_trials']}, segments="
            f"{p['common_segments']}, retained={p['retained_segments']}, "
            f"windows={p['windows']}"
        )
    for _, row in units_df.iterrows():
        print(
            f"units {row['position']:5s} {row['activity']:13s} "
            f"acc={row['acc_norm_mps2_mean']:.4f} m/s^2 "
            f"({row['acc_norm_g_mean']:.4f} g), "
            f"gyro_mean={row['gyro_norm_rads_mean']:.4f} rad/s"
        )
    return 0 if gate_passed else 2


if __name__ == "__main__":
    raise SystemExit(run_preflight())
