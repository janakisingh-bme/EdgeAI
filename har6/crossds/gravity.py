"""Gravity-aligned 6-channel features for HAR6 cross-dataset Phase 2.

The gravity estimate is a causal 3rd-order Butterworth 0.3 Hz low-pass of the
total acceleration.  Both datasets are transformed identically on continuous
time series:

* UCI: consecutive 128-sample windows with 50% overlap are validated and
  stitched back into continuous segments per subject/label before filtering,
  then re-windowed on the exact original grid.
* MotionSense: the Phase 1 continuous recording preprocessing (3-sample median
  and causal 20 Hz low-pass) is followed by the gravity low-pass and feature
  transform, then the Phase 1 2 s trim and 128/64 windowing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from .. import config, data
from . import preprocess

SAMPLING_RATE_HZ = preprocess.SAMPLING_RATE_HZ
GRAVITY_ORDER = 3
GRAVITY_CUTOFF_HZ = 0.3
OVERLAP_STEP = 64
OVERLAP_LENGTH = config.WINDOW_LENGTH - OVERLAP_STEP  # 64
OVERLAP_TOLERANCE = 1e-4

FEATURE_CHANNELS = (
    "vertical_linear_acc",
    "horizontal_linear_acc_mag",
    "total_acc_mag_minus_1",
    "vertical_gyro",
    "horizontal_gyro_mag",
    "gyro_mag",
)

_GRAVITY_SOS = butter(
    GRAVITY_ORDER,
    GRAVITY_CUTOFF_HZ,
    btype="low",
    fs=SAMPLING_RATE_HZ,
    output="sos",
)


@dataclass
class MotionSenseFeatureWindows:
    X_raw: np.ndarray          # (n, 128, 6) gravity-aligned unscaled features
    y: np.ndarray
    subjects: np.ndarray
    recordings: np.ndarray
    starts: np.ndarray
    n_recordings: int
    gravity_mag_mean: float
    gravity_mag_min: float
    gravity_mag_max: float
    source_dir: str


@dataclass
class GravityScalers:
    channels: tuple[str, ...]
    signal_mean: np.ndarray
    signal_scale: np.ndarray

    def transform_signal(self, X_raw: np.ndarray) -> np.ndarray:
        X = np.asarray(X_raw, dtype=np.float32)
        if X.shape[-1] != len(self.channels):
            raise ValueError(
                f"Expected {len(self.channels)} channels, got {X.shape[-1]}"
            )
        flat = X.reshape(-1, len(self.channels))
        scaled = (flat - self.signal_mean) / self.signal_scale
        return scaled.reshape(X.shape).astype(np.float32)


def gravity_features_from_signal(
    acc: np.ndarray, gyro: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (n, 6) features and (n,) gravity magnitude for one segment."""
    acc = np.asarray(acc, dtype=np.float64)
    gyro = np.asarray(gyro, dtype=np.float64)
    gravity = sosfilt(_GRAVITY_SOS, acc, axis=0)
    gnorm = np.linalg.norm(gravity, axis=1)
    safe_norm = np.where(gnorm > 1e-9, gnorm, 1.0)
    unit = gravity / safe_norm[:, None]
    unit = np.where((gnorm > 1e-9)[:, None], unit, 0.0)
    linear = acc - gravity
    vertical_lin = np.einsum("ij,ij->i", linear, unit)
    horizontal_lin = np.linalg.norm(
        linear - vertical_lin[:, None] * unit, axis=1
    )
    total_mag_minus_1 = np.linalg.norm(acc, axis=1) - 1.0
    vertical_gyro = np.einsum("ij,ij->i", gyro, unit)
    horizontal_gyro = np.linalg.norm(
        gyro - vertical_gyro[:, None] * unit, axis=1
    )
    gyro_mag = np.linalg.norm(gyro, axis=1)
    features = np.stack(
        [
            vertical_lin,
            horizontal_lin,
            total_mag_minus_1,
            vertical_gyro,
            horizontal_gyro,
            gyro_mag,
        ],
        axis=1,
    ).astype(np.float32)
    return features, gnorm.astype(np.float32)


def _overlap_matches(prev_window: np.ndarray, next_window: np.ndarray) -> bool:
    diff = np.max(
        np.abs(prev_window[OVERLAP_STEP:] - next_window[:OVERLAP_LENGTH])
    )
    return bool(diff <= OVERLAP_TOLERANCE)


def uci_gravity_features(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    dataset_name: str = "uci",
) -> tuple[np.ndarray, dict]:
    """Rebuild UCI continuous segments, transform, re-window in place."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    subjects = np.asarray(subjects, dtype=np.int64)
    if X.ndim != 3 or X.shape[1:] != (
        config.WINDOW_LENGTH,
        config.NUM_CHANNELS,
    ):
        raise ValueError(f"Unexpected UCI window array shape {X.shape}")

    n = len(X)
    segments = []
    start = 0
    overlap_diffs = []
    boundary_breaks = 0
    for i in range(1, n):
        same = subjects[i] == subjects[i - 1] and y[i] == y[i - 1]
        if same:
            prev = X[i - 1]
            nxt = X[i]
            diff = float(
                np.max(
                    np.abs(prev[OVERLAP_STEP:] - nxt[:OVERLAP_LENGTH])
                )
            )
            overlap_diffs.append(diff)
            if diff <= OVERLAP_TOLERANCE:
                continue
            boundary_breaks += 1
        segments.append((start, i - 1))
        start = i
    segments.append((start, n - 1))

    out = np.empty_like(X, dtype=np.float32)
    gravity_mags = []
    segment_lengths = []
    for seg_start, seg_end in segments:
        count = seg_end - seg_start + 1
        parts = [X[seg_start]]
        for k in range(seg_start + 1, seg_end + 1):
            parts.append(X[k, OVERLAP_STEP:])
        continuous = np.concatenate(parts, axis=0)
        expected = config.WINDOW_LENGTH + OVERLAP_STEP * (count - 1)
        if continuous.shape[0] != expected:
            raise RuntimeError(
                f"UCI segment reconstruction length {continuous.shape[0]} "
                f"!= {expected}"
            )
        feats, gnorm = gravity_features_from_signal(
            continuous[:, :3], continuous[:, 3:]
        )
        for offset in range(count):
            lo = OVERLAP_STEP * offset
            out[seg_start + offset] = feats[lo : lo + config.WINDOW_LENGTH]
        gravity_mags.append(gnorm)
        segment_lengths.append(int(count))

    overlap_arr = np.asarray(overlap_diffs, dtype=np.float64)
    gravity_all = np.concatenate(gravity_mags) if gravity_mags else np.zeros(0)
    info = {
        "dataset": dataset_name,
        "n_windows": int(n),
        "n_segments": int(len(segments)),
        "n_overlap_pairs_checked": int(len(overlap_arr)),
        "n_overlap_boundaries": int(boundary_breaks),
        "overlap_tolerance": OVERLAP_TOLERANCE,
        "max_continuous_overlap_diff": float(
            max([d for d in overlap_diffs if d <= OVERLAP_TOLERANCE], default=0.0)
        ),
        "segment_windows_min": int(min(segment_lengths)),
        "segment_windows_median": int(np.median(segment_lengths)),
        "segment_windows_max": int(max(segment_lengths)),
        "gravity_mag_mean": float(gravity_all.mean()),
        "gravity_mag_min": float(gravity_all.min()),
        "gravity_mag_max": float(gravity_all.max()),
        "gravity_std_by_segment_mean": float(
            np.mean([np.std(g) for g in gravity_mags])
        ),
    }
    return out, info


def load_motionsense_features(
    root: Path | str | None = None,
) -> MotionSenseFeatureWindows:
    from .preprocess import (
        ACTIVITY_MAP,
        DEFAULT_MOTIONSENSE_DIR,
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

    path_root = _resolve_motionsense_root(
        Path(root) if root is not None else DEFAULT_MOTIONSENSE_DIR
    )
    entries = _iter_recording_files(path_root)
    if not entries:
        raise ValueError(f"No mapped MotionSense recordings found under {path_root}")

    all_windows = []
    all_labels = []
    all_subjects = []
    all_recordings = []
    all_starts = []
    all_gravity = []
    n_recordings = 0
    for activity, subject, path in entries:
        arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] < 13:
            raise ValueError(f"Unexpected MotionSense columns in {path}")
        acc = -(arr[:, _GRAVITY_COLS] + arr[:, _USER_ACC_COLS])
        gyro = arr[:, _ROTATION_COLS]
        n_recordings += 1
        continuous = _preprocess_recording(acc, gyro)
        feats, gnorm = gravity_features_from_signal(
            continuous[:, :3], continuous[:, 3:]
        )
        if feats.shape[0] > 2 * TRIM_SAMPLES:
            trimmed = feats[TRIM_SAMPLES:-TRIM_SAMPLES]
        else:
            trimmed = feats[:0]
        if trimmed.shape[0] < WINDOW_LENGTH:
            continue
        starts = np.arange(
            0,
            trimmed.shape[0] - WINDOW_LENGTH + 1,
            WINDOW_STEP,
            dtype=np.int64,
        )
        if len(starts) == 0:
            continue
        windows = np.stack(
            [trimmed[s : s + WINDOW_LENGTH] for s in starts], axis=0
        ).astype(np.float32)
        label = ACTIVITY_MAP[activity]
        all_windows.append(windows)
        all_labels.append(np.full(len(starts), label, dtype=np.int64))
        all_subjects.append(np.full(len(starts), subject, dtype=np.int64))
        all_recordings.extend(
            [f"{path.parent.name}/{path.name}"] * len(starts)
        )
        all_starts.append(starts)
        all_gravity.append(gnorm)

    if not all_windows:
        raise ValueError("MotionSense gravity features produced no windows")
    gravity_all = np.concatenate(all_gravity)
    return MotionSenseFeatureWindows(
        X_raw=np.concatenate(all_windows, axis=0),
        y=np.concatenate(all_labels, axis=0),
        subjects=np.concatenate(all_subjects, axis=0),
        recordings=np.asarray(all_recordings, dtype=object),
        starts=np.concatenate(all_starts, axis=0),
        n_recordings=n_recordings,
        gravity_mag_mean=float(gravity_all.mean()),
        gravity_mag_min=float(gravity_all.min()),
        gravity_mag_max=float(gravity_all.max()),
        source_dir=str(path_root),
    )


def fit_gravity_scalers(X_train_raw: np.ndarray) -> GravityScalers:
    """Fit a new standard scaler on UCI training features only."""
    X = np.asarray(X_train_raw, dtype=np.float32)
    if X.shape[-1] != len(FEATURE_CHANNELS):
        raise ValueError(f"Unexpected feature channel count {X.shape[-1]}")
    flat = X.reshape(-1, len(FEATURE_CHANNELS)).astype(np.float64)
    mean = flat.mean(axis=0).astype(np.float32)
    scale = flat.std(axis=0).astype(np.float32)
    if np.any(scale <= 0):
        raise ValueError("Constant gravity feature encountered; cannot scale")
    return GravityScalers(
        channels=FEATURE_CHANNELS,
        signal_mean=mean,
        signal_scale=scale,
    )


def scaler_dict(scalers: GravityScalers) -> dict:
    return {
        "channels": list(scalers.channels),
        "signal_mean": scalers.signal_mean.tolist(),
        "signal_scale": scalers.signal_scale.tolist(),
        "gravity_filter": {
            "type": "butterworth",
            "btype": "low",
            "order": GRAVITY_ORDER,
            "cutoff_hz": GRAVITY_CUTOFF_HZ,
            "sampling_rate_hz": SAMPLING_RATE_HZ,
            "causal": True,
        },
        "fit_split": "UCI-HAR official training subjects only",
    }


def load_gravity_scalers(path: Path) -> GravityScalers:
    import json

    obj = json.loads(path.read_text(encoding="utf-8"))
    channels = tuple(obj["channels"])
    if channels != FEATURE_CHANNELS:
        raise ValueError(f"Unexpected gravity scaler channels {channels}")
    return GravityScalers(
        channels=channels,
        signal_mean=np.asarray(obj["signal_mean"], dtype=np.float32),
        signal_scale=np.asarray(obj["signal_scale"], dtype=np.float32),
    )
