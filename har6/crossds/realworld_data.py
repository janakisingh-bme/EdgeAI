"""Read-only RealWorld 2016 loading and preprocessing for zero-shot testing.

All data preparation rules are fixed in
``har6/results/crossds/realworld/PROTOCOL.md``.  This module never trains,
fits scalers, or invokes models.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .. import config
from .gravity import (
    FEATURE_CHANNELS,
    gravity_features_from_signal,
    load_gravity_scalers,
)
from .preprocess import (
    TRIM_SAMPLES,
    WINDOW_LENGTH,
    WINDOW_STEP,
    _preprocess_recording,
    load_frozen_scalers,
)

# Paths are anchored to the repository/project root, not the current cwd.
PROJECT_ROOT = config.PROJECT_ROOT
REALWORLD_ROOT = PROJECT_ROOT / "realworld2016_dataset"
REALWORLD_RESULTS_DIR = config.RESULTS_DIR / "crossds" / "realworld"
PROTOCOL_PATH = REALWORLD_RESULTS_DIR / "PROTOCOL.md"
PREFLIGHT_DIR = REALWORLD_RESULTS_DIR / "preflight"
EVALUATION_DIR = REALWORLD_RESULTS_DIR / "evaluation"

GRAVITY_RUNS_DIR = config.RESULTS_DIR / "crossds" / "gravity" / "runs"
RAW_RUNS_DIR = config.RESULTS_DIR / "runs" / "baseline"
RAW_SCALER_PATH = config.RESULTS_DIR / "scalers.json"
GRAVITY_SCALER_PATH = config.RESULTS_DIR / "crossds" / "gravity" / "scalers.json"

REALWORLD_ACTIVITIES = (
    "walking",
    "climbingup",
    "climbingdown",
    "sitting",
    "standing",
    "lying",
)
ACTIVITY_TO_LABEL = {
    "walking": 0,
    "climbingup": 1,
    "climbingdown": 2,
    "sitting": 3,
    "standing": 4,
    "lying": 5,
}
LABEL_TO_ACTIVITY = tuple(config.ACTIVITIES)
POSITIONS = ("waist", "thigh")
PRIMARY_POSITION = "waist"
SECONDARY_POSITION = "thigh"
MODELS = tuple(config.MODEL_NAMES)
SEEDS = tuple(config.SEEDS)
PRECISIONS = ("float32", "int8")
FAMILIES = ("gravity", "raw_baseline")

ACC_STANDARD_GRAVITY = 9.80665
SAMPLE_RATE_HZ = 50.0
SAMPLE_PERIOD_MS = 20
MAX_GAP_MS = 200
ACC_MPS2_TO_G = 1.0 / ACC_STANDARD_GRAVITY
RAW_CHANNELS = tuple(config.CHANNELS)

# Guard the protocol constants against accidental drift.
assert WINDOW_LENGTH == 128
assert WINDOW_STEP == 64
assert TRIM_SAMPLES == 100
assert len(RAW_CHANNELS) == 6
assert len(FEATURE_CHANNELS) == 6


@dataclass
class Segment:
    subject: int
    activity: str
    label: int
    position: str
    trial: int
    segment_index: int
    t_start_ms: int
    t_end_ms: int
    n_samples: int
    acc_mps2: np.ndarray   # (n, 3), synchronized 50 Hz, original RealWorld signs
    gyro_rads: np.ndarray  # (n, 3), synchronized 50 Hz, rad/s
    # Samples to drop only for the 2 s trial-start / trial-end trim.
    trim_start_samples: int = 0
    trim_end_samples: int = 0


def subject_ids() -> list[int]:
    if not REALWORLD_ROOT.is_dir():
        raise FileNotFoundError(f"RealWorld root not found: {REALWORLD_ROOT}")
    subjects = []
    for path in REALWORLD_ROOT.iterdir():
        if not path.is_dir():
            continue
        match = re.fullmatch(r"proband(\d+)", path.name)
        if match:
            subjects.append(int(match.group(1)))
    subjects = sorted(subjects)
    if not subjects:
        raise ValueError(f"No proband* directories under {REALWORLD_ROOT}")
    return subjects


def data_zip_path(subject: int, activity: str, sensor: str) -> Path:
    if sensor not in ("acc", "gyr"):
        raise ValueError(f"Unknown sensor {sensor}")
    return (
        REALWORLD_ROOT
        / f"proband{subject}"
        / "data"
        / f"{sensor}_{activity}_csv.zip"
    )


def tflite_path(family: str, model: str, seed: int, precision: str) -> Path:
    if family == "gravity":
        base = GRAVITY_RUNS_DIR
    elif family == "raw_baseline":
        base = RAW_RUNS_DIR
    else:
        raise ValueError(f"Unknown model family {family}")
    return base / model / f"seed{seed}" / f"{precision}.tflite"


def manifest_path(family: str, model: str, seed: int, precision: str) -> Path:
    if family == "gravity":
        base = GRAVITY_RUNS_DIR
    elif family == "raw_baseline":
        base = RAW_RUNS_DIR
    else:
        raise ValueError(f"Unknown model family {family}")
    return base / model / f"seed{seed}" / f"manifest_{precision}.json"


def _trial_number(name: str) -> int:
    """Extract trial number from nested RealWorld archive names.

    Examples: ``acc_climbingup_1_csv.zip`` -> 1,
    ``gyr_climbingup_csv.zip`` -> 1, ``gyr_climbingup_2_csv.zip`` -> 2.
    """
    base = Path(name).name
    match = re.search(r"_(\d+)_csv\.zip$", base, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    if re.search(r"_csv\.zip$", base, flags=re.IGNORECASE):
        return 1
    raise ValueError(f"Cannot determine trial number from {name!r}")


def _read_location_csv(
    archive: ZipFile, position: str, label: str
) -> pd.DataFrame:
    suffix = f"_{position}.csv".lower()
    members = [
        n for n in archive.namelist() if n.lower().endswith(suffix)
    ]
    if len(members) != 1:
        raise ValueError(
            f"Expected exactly one {position} CSV in {label}; "
            f"found {members}"
        )
    with archive.open(members[0]) as handle:
        frame = pd.read_csv(handle)
    required = {"attr_time", "attr_x", "attr_y", "attr_z"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)} in {label}")
    return frame


def _extract_trial_frames(
    zip_path: Path, position: str
) -> dict[int, pd.DataFrame]:
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing RealWorld archive: {zip_path}")
    bundles: dict[int, pd.DataFrame] = {}
    with ZipFile(zip_path) as outer:
        nested = [
            n for n in outer.namelist() if n.lower().endswith(".zip")
        ]
        if nested:
            for inner_name in nested:
                trial = _trial_number(inner_name)
                if trial in bundles:
                    raise ValueError(
                        f"Duplicate trial {trial} in {zip_path}: {inner_name}"
                    )
                raw = outer.read(inner_name)
                with ZipFile(io.BytesIO(raw)) as inner:
                    bundles[trial] = _read_location_csv(
                        inner, position, f"{zip_path}::{inner_name}"
                    )
        else:
            bundles[1] = _read_location_csv(
                outer, position, str(zip_path)
            )
    return bundles


def load_trial_pairs(
    subject: int, activity: str, position: str
) -> list[tuple[int, pd.DataFrame, pd.DataFrame]]:
    acc_path = data_zip_path(subject, activity, "acc")
    gyr_path = data_zip_path(subject, activity, "gyr")
    acc_bundles = _extract_trial_frames(acc_path, position)
    gyr_bundles = _extract_trial_frames(gyr_path, position)
    if set(acc_bundles) != set(gyr_bundles):
        raise ValueError(
            f"Trial mismatch for proband{subject}/{activity}/{position}: "
            f"acc={sorted(acc_bundles)} gyr={sorted(gyr_bundles)}"
        )
    return [
        (trial, acc_bundles[trial], gyr_bundles[trial])
        for trial in sorted(acc_bundles)
    ]


def _clean_sensor(
    frame: pd.DataFrame, label: str
) -> tuple[np.ndarray, np.ndarray, dict]:
    times = frame["attr_time"].to_numpy(dtype=np.int64)
    values = frame[["attr_x", "attr_y", "attr_z"]].to_numpy(
        dtype=np.float64
    )
    if len(times) == 0:
        raise ValueError(f"Empty sensor frame: {label}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Non-finite signal values in {label}")
    if not np.all(np.isfinite(times.astype(np.float64))):
        raise ValueError(f"Non-finite timestamps in {label}")
    out_of_order = int(np.sum(np.diff(times) < 0))
    order = np.argsort(times, kind="stable")
    times = times[order]
    values = values[order]
    unique_times, inverse, counts = np.unique(
        times, return_inverse=True, return_counts=True
    )
    duplicate_count = int(len(times) - len(unique_times))
    if duplicate_count:
        sums = np.zeros((len(unique_times), 3), dtype=np.float64)
        np.add.at(sums, inverse, values)
        values = sums / counts[:, None]
    diffs = (
        np.diff(unique_times)
        if len(unique_times) > 1
        else np.empty(0, dtype=np.int64)
    )
    stats = {
        "n_raw_samples": int(len(frame)),
        "n_unique_times": int(len(unique_times)),
        "duplicate_timestamps": duplicate_count,
        "out_of_order_timestamps": out_of_order,
        "first_time_ms": int(unique_times[0]),
        "last_time_ms": int(unique_times[-1]),
        "min_gap_ms": int(np.min(diffs)) if len(diffs) else 0,
        "max_gap_ms": int(np.max(diffs)) if len(diffs) else 0,
        "gap_durations_gt_200ms_ms": [
            int(value) for value in diffs[diffs > MAX_GAP_MS]
        ],
    }
    return unique_times, values, stats


def _continuous_intervals(
    times: np.ndarray,
) -> list[tuple[int, int]]:
    if len(times) == 0:
        return []
    breaks = np.where(np.diff(times) > MAX_GAP_MS)[0] + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(times)]
    return [
        (int(times[start]), int(times[end - 1]))
        for start, end in zip(starts, ends)
    ]


def trim_trial_boundaries(segments: list[Segment]) -> None:
    """Mark the 2 s trial-start / trial-end trim on synchronized segments.

    The trim is applied only at the start and end of the original paired
    trial timeline.  Internal gap-split boundaries are left untouched.
    """
    if not segments:
        return
    trial_start_ms = segments[0].t_start_ms
    trial_end_ms = segments[-1].t_end_ms
    keep_from_ms = trial_start_ms + TRIM_SAMPLES * SAMPLE_PERIOD_MS
    keep_until_ms = trial_end_ms - TRIM_SAMPLES * SAMPLE_PERIOD_MS
    for segment in segments:
        times_ms = (
            segment.t_start_ms
            + np.arange(segment.n_samples, dtype=np.int64) * SAMPLE_PERIOD_MS
        )
        keep = (times_ms >= keep_from_ms) & (times_ms <= keep_until_ms)
        indices = np.flatnonzero(keep)
        if len(indices) == 0:
            segment.trim_start_samples = int(segment.n_samples)
            segment.trim_end_samples = 0
        else:
            segment.trim_start_samples = int(indices[0])
            segment.trim_end_samples = int(
                segment.n_samples - 1 - indices[-1]
            )


def synchronize_trial(
    acc_frame: pd.DataFrame,
    gyro_frame: pd.DataFrame,
    subject: int,
    activity: str,
    position: str,
    trial: int,
    acc_label: str,
    gyro_label: str,
) -> tuple[list[Segment], dict]:
    """Synchronize one acc/gyro trial at 50 Hz on gap-free common intervals."""
    t_acc, acc_mps2, acc_stats = _clean_sensor(acc_frame, acc_label)
    t_gyro, gyro_rads, gyro_stats = _clean_sensor(
        gyro_frame, gyro_label
    )
    acc_intervals = _continuous_intervals(t_acc)
    gyro_intervals = _continuous_intervals(t_gyro)

    segments: list[Segment] = []
    i = 0
    j = 0
    while i < len(acc_intervals) and j < len(gyro_intervals):
        lo = max(acc_intervals[i][0], gyro_intervals[j][0])
        hi = min(acc_intervals[i][1], gyro_intervals[j][1])
        if hi >= lo:
            grid_start = ((lo + SAMPLE_PERIOD_MS - 1) // SAMPLE_PERIOD_MS) * SAMPLE_PERIOD_MS
            grid_end = (hi // SAMPLE_PERIOD_MS) * SAMPLE_PERIOD_MS
            if grid_start <= grid_end:
                grid = np.arange(
                    grid_start,
                    grid_end + 1,
                    SAMPLE_PERIOD_MS,
                    dtype=np.int64,
                )
                acc_grid = np.column_stack(
                    [
                        np.interp(grid, t_acc, acc_mps2[:, c])
                        for c in range(3)
                    ]
                )
                gyro_grid = np.column_stack(
                    [
                        np.interp(grid, t_gyro, gyro_rads[:, c])
                        for c in range(3)
                    ]
                )
                segments.append(
                    Segment(
                        subject=int(subject),
                        activity=activity,
                        label=ACTIVITY_TO_LABEL[activity],
                        position=position,
                        trial=int(trial),
                        segment_index=len(segments),
                        t_start_ms=int(grid[0]),
                        t_end_ms=int(grid[-1]),
                        n_samples=int(len(grid)),
                        acc_mps2=acc_grid,
                        gyro_rads=gyro_grid,
                    )
                )
        if acc_intervals[i][1] < gyro_intervals[j][1]:
            i += 1
        elif acc_intervals[i][1] > gyro_intervals[j][1]:
            j += 1
        else:
            i += 1
            j += 1

    trim_trial_boundaries(segments)
    common_gap_durations = [
        int(segments[k + 1].t_start_ms - segments[k].t_end_ms)
        for k in range(len(segments) - 1)
        if segments[k + 1].t_start_ms - segments[k].t_end_ms > MAX_GAP_MS
    ]
    meta = {
        "sync": {
            "acc": acc_stats,
            "gyr": gyro_stats,
            "acc_intervals": len(acc_intervals),
            "gyr_intervals": len(gyro_intervals),
            "acc_gaps_gt_200ms": max(0, len(acc_intervals) - 1),
            "gyr_gaps_gt_200ms": max(0, len(gyro_intervals) - 1),
            "acc_gap_durations_ms": acc_stats[
                "gap_durations_gt_200ms_ms"
            ],
            "gyr_gap_durations_ms": gyro_stats[
                "gap_durations_gt_200ms_ms"
            ],
            "common_gap_durations_ms": common_gap_durations,
            "common_segments": len(segments),
            "synchronized_samples": int(
                sum(seg.n_samples for seg in segments)
            ),
            "trim_start_ms": TRIM_SAMPLES * SAMPLE_PERIOD_MS,
            "trim_end_ms": TRIM_SAMPLES * SAMPLE_PERIOD_MS,
        }
    }
    return segments, meta


def window_array(
    signal: np.ndarray,
    trim_start: int = 0,
    trim_end: int = 0,
) -> np.ndarray:
    """Apply trial-boundary trim samples, then cut 128-sample windows."""
    arr = np.asarray(signal)
    start = max(0, int(trim_start))
    stop = arr.shape[0] - max(0, int(trim_end))
    trimmed = arr[start:stop] if stop > start else arr[:0]
    if trimmed.shape[0] < WINDOW_LENGTH:
        return np.empty(
            (0, WINDOW_LENGTH, len(FEATURE_CHANNELS)), dtype=np.float32
        )
    starts = np.arange(
        0,
        trimmed.shape[0] - WINDOW_LENGTH + 1,
        WINDOW_STEP,
        dtype=np.int64,
    )
    if len(starts) == 0:
        return np.empty(
            (0, WINDOW_LENGTH, len(FEATURE_CHANNELS)), dtype=np.float32
        )
    return np.stack(
        [trimmed[start : start + WINDOW_LENGTH] for start in starts],
        axis=0,
    ).astype(np.float32)


def preprocess_segment_windows(
    segment: Segment,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw-channel windows, gravity-feature windows) for one segment.

    Both arrays are unscaled and use the exact frozen cross-dataset chains.
    """
    acc_g = np.asarray(segment.acc_mps2, dtype=np.float64) * ACC_MPS2_TO_G
    gyro = np.asarray(segment.gyro_rads, dtype=np.float64)
    # Existing Phase 1 preprocessing: median-3 then causal 20 Hz low-pass,
    # with filters reset for every gap-split segment (full segment is filtered).
    processed = _preprocess_recording(acc_g, gyro)
    gravity_features, _ = gravity_features_from_signal(
        processed[:, :3], processed[:, 3:]
    )
    # Trial-start / trial-end trim only; internal gap boundaries are not trimmed.
    raw_windows = window_array(
        processed, segment.trim_start_samples, segment.trim_end_samples
    )
    gravity_windows = window_array(
        gravity_features,
        segment.trim_start_samples,
        segment.trim_end_samples,
    )
    if raw_windows.shape[0] != gravity_windows.shape[0]:
        raise RuntimeError("Raw and gravity window counts differ")
    return raw_windows, gravity_windows


def iter_synchronized_trials(position: str):
    """Yield (subject, activity, trial, meta, segments) deterministically."""
    for subject in subject_ids():
        for activity in REALWORLD_ACTIVITIES:
            for trial, acc_frame, gyro_frame in load_trial_pairs(
                subject, activity, position
            ):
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
                yield subject, activity, trial, meta, segments


def load_scalers():
    raw = load_frozen_scalers(RAW_SCALER_PATH)
    gravity = load_gravity_scalers(GRAVITY_SCALER_PATH)
    if tuple(raw.channels) != RAW_CHANNELS:
        raise ValueError("Raw scaler channels do not match config.CHANNELS")
    if tuple(gravity.channels) != tuple(FEATURE_CHANNELS):
        raise ValueError("Gravity scaler channels do not match feature order")
    return raw, gravity
