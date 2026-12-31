"""MotionSense preprocessing and application of the frozen UCI scalers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfilt

from .. import config, data

# Default to the repository copy of the MotionSense archive.  The loader also
# accepts either the outer archive folder or the inner A_DeviceMotion_data
# folder.
DEFAULT_MOTIONSENSE_DIR = (
    config.PROJECT_ROOT / "archive" / "A_DeviceMotion_data"
)

SAMPLING_RATE_HZ = 50.0
TRIM_SECONDS = 2.0
TRIM_SAMPLES = int(round(TRIM_SECONDS * SAMPLING_RATE_HZ))
WINDOW_LENGTH = config.WINDOW_LENGTH
WINDOW_STEP = 64

MEDIAN_KERNEL = 3
LOWPASS_ORDER = 3
LOWPASS_CUTOFF_HZ = 20.0

# MotionSense folder prefix -> UCI class index (config.ACTIVITIES order).
# Jog is intentionally dropped.
ACTIVITY_MAP = {
    "wlk": 0,  # WALKING
    "ups": 1,  # WALKING_UPSTAIRS
    "dws": 2,  # WALKING_DOWNSTAIRS
    "sit": 3,  # SITTING
    "std": 4,  # STANDING
}
SHARED_LABELS = tuple(sorted(ACTIVITY_MAP.values()))
LAYING_INDEX = config.ACTIVITIES.index("LAYING")
SHARED_ACTIVITIES = tuple(config.ACTIVITIES[i] for i in SHARED_LABELS)

# Column indices after the unnamed row index in MotionSense CSV files.
_GRAVITY_COLS = slice(4, 7)
_ROTATION_COLS = slice(7, 10)
_USER_ACC_COLS = slice(10, 13)


@dataclass
class MotionSenseWindows:
    X_raw: np.ndarray          # (n, 128, 6) float32, unscaled
    y: np.ndarray              # (n,) int64, UCI class indices 0-4
    subjects: np.ndarray       # (n,) int64
    recordings: np.ndarray     # (n,) object/str recording identifier
    starts: np.ndarray         # (n,) int64 start sample after trimming
    n_recordings: int
    source_dir: str


@dataclass(frozen=True)
class FrozenScalers:
    channels: tuple[str, ...]
    signal_mean: np.ndarray
    signal_scale: np.ndarray
    stats_mean: np.ndarray
    stats_scale: np.ndarray

    def transform_signal(self, X_raw: np.ndarray) -> np.ndarray:
        """Apply the saved UCI signal scaler without fitting anything."""
        X = np.asarray(X_raw, dtype=np.float32)
        if X.shape[-1] != config.NUM_CHANNELS:
            raise ValueError(
                f"Expected {config.NUM_CHANNELS} channels, got {X.shape[-1]}"
            )
        flat = X.reshape(-1, config.NUM_CHANNELS)
        scaled = (flat - self.signal_mean) / self.signal_scale
        return scaled.reshape(X.shape).astype(np.float32)

    def transform_stats(self, X_raw: np.ndarray) -> np.ndarray:
        """Apply the saved UCI signal + stats scalers to raw windows."""
        stats_raw = data.compute_stats(np.asarray(X_raw, dtype=np.float32))
        scaled = (stats_raw - self.stats_mean) / self.stats_scale
        return scaled.astype(np.float32)


def load_frozen_scalers(path: Path | None = None) -> FrozenScalers:
    """Load the committed UCI training scalers; fail if malformed."""
    path = Path(path) if path is not None else config.RESULTS_DIR / "scalers.json"
    obj = json.loads(path.read_text(encoding="utf-8"))
    channels = tuple(obj["channels"])
    if channels != tuple(config.CHANNELS):
        raise ValueError(
            f"Saved scaler channels {channels} do not match {tuple(config.CHANNELS)}"
        )
    signal_mean = np.asarray(obj["signal_mean"], dtype=np.float32)
    signal_scale = np.asarray(obj["signal_scale"], dtype=np.float32)
    stats_mean = np.asarray(obj["stats_mean"], dtype=np.float32)
    stats_scale = np.asarray(obj["stats_scale"], dtype=np.float32)
    if signal_mean.shape != (config.NUM_CHANNELS,) or signal_scale.shape != (
        config.NUM_CHANNELS,
    ):
        raise ValueError("Saved signal scaler has the wrong shape")
    if stats_mean.shape != (config.STATS_DIM,) or stats_scale.shape != (
        config.STATS_DIM,
    ):
        raise ValueError("Saved stats scaler has the wrong shape")
    if np.any(signal_scale <= 0) or np.any(stats_scale <= 0):
        raise ValueError("Saved scaler contains non-positive scale")
    return FrozenScalers(
        channels=channels,
        signal_mean=signal_mean,
        signal_scale=signal_scale,
        stats_mean=stats_mean,
        stats_scale=stats_scale,
    )


def _resolve_motionsense_root(root: Path) -> Path:
    root = Path(root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"MotionSense directory not found: {root}")
    # The archive may be the outer folder containing A_DeviceMotion_data and
    # a macOS metadata folder, or the inner folder directly.
    nested = root / "A_DeviceMotion_data"
    has_activity_dirs = any(
        p.is_dir() and re.match(r"^[a-z]+_\d+$", p.name)
        for p in root.iterdir()
    )
    if not has_activity_dirs and nested.is_dir():
        root = nested.resolve()
    return root


def _iter_recording_files(root: Path):
    """Yield (activity_prefix, subject, path) sorted deterministically."""
    entries = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("__MACOSX"):
            continue
        match = re.match(r"^([a-z]+)_(\d+)$", folder.name)
        if not match:
            continue
        activity = match.group(1)
        if activity not in ACTIVITY_MAP:
            # jog is intentionally dropped; unknown activities are also skipped
            continue
        for path in sorted(folder.glob("sub_*.csv")):
            submatch = re.match(r"^sub_(\d+)\.csv$", path.name)
            if not submatch:
                continue
            entries.append((activity, int(submatch.group(1)), path))
    # Sort by activity order in UCI mapping, then subject, then folder trial.
    entries.sort(key=lambda item: (ACTIVITY_MAP[item[0]], item[1], item[2].parent.name))
    return entries


def _preprocess_recording(acc: np.ndarray, gyro: np.ndarray) -> np.ndarray:
    """Median filter then causal 3rd-order Butterworth 20 Hz low-pass."""
    signal = np.concatenate([acc, gyro], axis=1).astype(np.float64, copy=False)
    # A 3-sample median filter per channel; boundary handling is irrelevant to
    # the retained samples because 2 s are trimmed from both ends.
    signal = median_filter(signal, size=(MEDIAN_KERNEL, 1), mode="nearest")
    sos = butter(
        LOWPASS_ORDER,
        LOWPASS_CUTOFF_HZ,
        btype="low",
        fs=SAMPLING_RATE_HZ,
        output="sos",
    )
    # sosfilt is causal (one pass only), unlike sosfiltfilt.
    signal = sosfilt(sos, signal, axis=0)
    return signal.astype(np.float32)


def load_motionsense(
    root: Path | str | None = None,
) -> MotionSenseWindows:
    """Load, preprocess and window MotionSense; never fits or scales."""
    root = _resolve_motionsense_root(
        Path(root) if root is not None else DEFAULT_MOTIONSENSE_DIR
    )
    entries = _iter_recording_files(root)
    if not entries:
        raise ValueError(f"No mapped MotionSense recordings found under {root}")

    all_windows = []
    all_labels = []
    all_subjects = []
    all_recordings = []
    all_starts = []
    n_recordings = 0

    for activity, subject, path in entries:
        arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] < 13:
            raise ValueError(f"Unexpected MotionSense columns in {path}")
        gravity = arr[:, _GRAVITY_COLS]
        rotation = arr[:, _ROTATION_COLS]
        user_acc = arr[:, _USER_ACC_COLS]
        # iOS acceleration -> Android sign convention, in g.
        acc = -(gravity + user_acc)
        gyro = rotation
        n_recordings += 1

        processed = _preprocess_recording(acc, gyro)
        if processed.shape[0] > 2 * TRIM_SAMPLES:
            trimmed = processed[TRIM_SAMPLES:-TRIM_SAMPLES]
        else:
            trimmed = processed[:0]
        if trimmed.shape[0] < WINDOW_LENGTH:
            continue
        starts = np.arange(
            0, trimmed.shape[0] - WINDOW_LENGTH + 1, WINDOW_STEP, dtype=np.int64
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
        all_recordings.extend([f"{path.parent.name}/{path.name}"] * len(starts))
        all_starts.append(starts)

    if not all_windows:
        raise ValueError("MotionSense produced no windows")

    return MotionSenseWindows(
        X_raw=np.concatenate(all_windows, axis=0),
        y=np.concatenate(all_labels, axis=0),
        subjects=np.concatenate(all_subjects, axis=0),
        recordings=np.asarray(all_recordings, dtype=object),
        starts=np.concatenate(all_starts, axis=0),
        n_recordings=n_recordings,
        source_dir=str(root),
    )
