"""Dataset loading, subject splits, scalers and the physics statistics branch.

The official UCI-HAR train/test split is subject-disjoint.  The official test
set is used only for final evaluation.  A group split of the official training
subjects gives a validation fold for class-weight and bias selection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from . import config


@dataclass
class Split:
    X_train: np.ndarray
    S_train: np.ndarray
    y_train: np.ndarray
    subj_train: np.ndarray
    X_val: Optional[np.ndarray]
    S_val: Optional[np.ndarray]
    y_val: Optional[np.ndarray]
    subj_val: Optional[np.ndarray]
    X_test: np.ndarray
    S_test: np.ndarray
    y_test: np.ndarray
    subj_test: np.ndarray
    signal_mean: np.ndarray
    signal_scale: np.ndarray
    stats_mean: np.ndarray
    stats_scale: np.ndarray
    calibration_indices: np.ndarray
    train_subjects: list[int]
    val_subjects: list[int]

    def scaler_dict(self) -> dict:
        return {
            "channels": list(config.CHANNELS),
            "signal_mean": self.signal_mean.tolist(),
            "signal_scale": self.signal_scale.tolist(),
            "stats_mean": self.stats_mean.tolist(),
            "stats_scale": self.stats_scale.tolist(),
            "stats_layout": [f"{c}_mean" for c in config.CHANNELS]
            + [f"{c}_std" for c in config.CHANNELS],
        }


def _read_windows(signals_dir: Path, split: str) -> np.ndarray:
    arrays = [
        np.loadtxt(signals_dir / f"{channel}_{split}.txt", dtype=np.float32)
        for channel in config.CHANNELS
    ]
    # (n, 128, 6)
    return np.stack(arrays, axis=2).astype(np.float32)


def _raw_path() -> Path:
    return config.CACHE_DIR / "har6_raw.npz"


def load_raw(refresh: bool = False) -> dict[str, np.ndarray]:
    """Load the six selected channels and labels, with a small npz cache."""
    path = _raw_path()
    if path.exists() and not refresh:
        with np.load(path) as z:
            return {k: z[k] for k in z.files}

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw = {
        "X_train": _read_windows(config.TRAIN_SIGNALS_DIR, "train"),
        "y_train": np.loadtxt(
            config.DATASET_DIR / "train" / "y_train.txt", dtype=np.int64
        )
        - 1,
        "subj_train": np.loadtxt(
            config.DATASET_DIR / "train" / "subject_train.txt", dtype=np.int64
        ),
        "X_test": _read_windows(config.TEST_SIGNALS_DIR, "test"),
        "y_test": np.loadtxt(
            config.DATASET_DIR / "test" / "y_test.txt", dtype=np.int64
        )
        - 1,
        "subj_test": np.loadtxt(
            config.DATASET_DIR / "test" / "subject_test.txt", dtype=np.int64
        ),
    }
    np.savez_compressed(path, **raw)
    return raw


def compute_stats(X: np.ndarray) -> np.ndarray:
    """Per-window per-channel mean and population std, shape (n, 12)."""
    mean = X.mean(axis=1, dtype=np.float64).astype(np.float32)
    std = X.std(axis=1, dtype=np.float64).astype(np.float32)
    return np.concatenate([mean, std], axis=1).astype(np.float32)


def subject_split(
    subjects: np.ndarray, n_val: int = config.VAL_SUBJECTS, seed: int = config.SWEEP_SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Return window indices for a subject-disjoint train/validation split."""
    n_groups = len(np.unique(subjects))
    if n_groups <= n_val:
        raise ValueError(f"Need more than {n_val} train subjects, got {n_groups}.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=n_val, random_state=seed)
    train_idx, val_idx = next(
        splitter.split(np.zeros(len(subjects)), groups=subjects)
    )
    return train_idx, val_idx


def calibration_indices(
    y: np.ndarray, n: int = config.CALIBRATION_WINDOWS, seed: int = config.CALIBRATION_SEED
) -> np.ndarray:
    n = min(n, len(y))
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=seed)
    idx, _ = next(splitter.split(np.zeros(len(y)), y))
    return np.sort(idx.astype(np.int64))


def prepare(use_validation: bool = False, seed: int = config.SWEEP_SEED) -> Split:
    """Build scaled train/validation/test arrays and the stats branch.

    For validation runs the scalers are fit on the 17 training subjects only.
    For final runs they are fit on all 21 official training subjects.  The
    test set is transformed with those scalers but never used to fit them.
    """
    raw = load_raw()
    X_train_raw_all = raw["X_train"]
    y_train_all = raw["y_train"]
    subj_train_all = raw["subj_train"]

    if use_validation:
        tr_idx, val_idx = subject_split(subj_train_all, seed=seed)
        X_fit_raw = X_train_raw_all[tr_idx]
        X_val_raw = X_train_raw_all[val_idx]
        y_val = y_train_all[val_idx].astype(np.int64)
        subj_val = subj_train_all[val_idx].astype(np.int64)
    else:
        tr_idx = np.arange(len(y_train_all), dtype=np.int64)
        X_fit_raw = X_train_raw_all
        X_val_raw = None
        y_val = None
        subj_val = None

    y_train = y_train_all[tr_idx].astype(np.int64)
    subj_train = subj_train_all[tr_idx].astype(np.int64)

    signal_scaler = StandardScaler().fit(
        X_fit_raw.reshape(-1, config.NUM_CHANNELS)
    )
    X_train = signal_scaler.transform(
        X_fit_raw.reshape(-1, config.NUM_CHANNELS)
    ).reshape(X_fit_raw.shape).astype(np.float32)

    S_fit_raw = compute_stats(X_fit_raw)
    stats_scaler = StandardScaler().fit(S_fit_raw)
    S_train = stats_scaler.transform(S_fit_raw).astype(np.float32)

    if use_validation:
        assert X_val_raw is not None and y_val is not None and subj_val is not None
        X_val = signal_scaler.transform(
            X_val_raw.reshape(-1, config.NUM_CHANNELS)
        ).reshape(X_val_raw.shape).astype(np.float32)
        S_val = stats_scaler.transform(compute_stats(X_val_raw)).astype(np.float32)
    else:
        X_val = S_val = None

    X_test_raw = raw["X_test"]
    X_test = signal_scaler.transform(
        X_test_raw.reshape(-1, config.NUM_CHANNELS)
    ).reshape(X_test_raw.shape).astype(np.float32)
    S_test = stats_scaler.transform(compute_stats(X_test_raw)).astype(np.float32)
    y_test = raw["y_test"].astype(np.int64)
    subj_test = raw["subj_test"].astype(np.int64)

    cal_idx = calibration_indices(y_train)

    return Split(
        X_train=X_train,
        S_train=S_train,
        y_train=y_train,
        subj_train=subj_train,
        X_val=X_val,
        S_val=S_val,
        y_val=y_val,
        subj_val=subj_val,
        X_test=X_test,
        S_test=S_test,
        y_test=y_test,
        subj_test=subj_test,
        signal_mean=signal_scaler.mean_.astype(np.float32),
        signal_scale=signal_scaler.scale_.astype(np.float32),
        stats_mean=stats_scaler.mean_.astype(np.float32),
        stats_scale=stats_scaler.scale_.astype(np.float32),
        calibration_indices=cal_idx,
        train_subjects=sorted(int(v) for v in np.unique(subj_train)),
        val_subjects=sorted(int(v) for v in np.unique(subj_val))
        if subj_val is not None
        else [],
    )


def manifest(split: Split, use_validation: bool) -> dict:
    """Small JSON-serialisable description of the split for provenance."""
    return {
        "use_validation": use_validation,
        "channels": list(config.CHANNELS),
        "window_length": config.WINDOW_LENGTH,
        "num_classes": config.NUM_CLASSES,
        "activities": list(config.ACTIVITIES),
        "n_train": int(len(split.y_train)),
        "n_val": int(len(split.y_val)) if split.y_val is not None else 0,
        "n_test": int(len(split.y_test)),
        "train_subjects": split.train_subjects,
        "val_subjects": split.val_subjects,
        "test_subjects": sorted(int(v) for v in np.unique(split.subj_test)),
        "train_class_counts": np.bincount(
            split.y_train, minlength=config.NUM_CLASSES
        ).tolist(),
        "val_class_counts": np.bincount(
            split.y_val, minlength=config.NUM_CLASSES
        ).tolist()
        if split.y_val is not None
        else [],
        "test_class_counts": np.bincount(
            split.y_test, minlength=config.NUM_CLASSES
        ).tolist(),
        "calibration_windows": int(len(split.calibration_indices)),
        "calibration_class_counts": np.bincount(
            split.y_train[split.calibration_indices], minlength=config.NUM_CLASSES
        ).tolist(),
        "scalers": split.scaler_dict(),
    }


def save_manifest(split: Split, use_validation: bool, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest(split, use_validation), indent=2))
