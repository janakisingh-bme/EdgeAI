"""Five-class metrics for cross-dataset evaluation (6-output models unmasked)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from .. import config, metrics as har_metrics
from .preprocess import LAYING_INDEX, SHARED_ACTIVITIES, SHARED_LABELS

ALL_LABELS = list(SHARED_LABELS) + [LAYING_INDEX]


def shared_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Metrics over the five shared classes; LAYING predictions are errors.

    The models keep all six outputs and nothing is masked.  y_true must only
    contain the five shared labels; y_pred may contain LAYING (index 5), which
    is counted as an error and recorded separately.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred lengths differ")
    if np.any((y_true < 0) | (y_true >= len(SHARED_LABELS))):
        raise ValueError("y_true must contain only the five shared class labels")

    labels = list(SHARED_LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=ALL_LABELS)
    lay_pred = y_pred == LAYING_INDEX
    lay_count = int(lay_pred.sum())
    lay_by_true = {}
    for label, activity in zip(SHARED_LABELS, SHARED_ACTIVITIES):
        lay_by_true[activity] = int(
            np.sum((y_true == label) & (y_pred == LAYING_INDEX))
        )
    static_f1 = float(
        har_metrics.static_macro_f1(y_true, y_pred)
    )
    return {
        "n_windows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "static_macro_f1": static_f1,
        "sitting_precision": float(precision[config.SITTING_INDEX]),
        "sitting_recall": float(recall[config.SITTING_INDEX]),
        "sitting_f1": float(f1[config.SITTING_INDEX]),
        "standing_precision": float(precision[config.STANDING_INDEX]),
        "standing_recall": float(recall[config.STANDING_INDEX]),
        "standing_f1": float(f1[config.STANDING_INDEX]),
        "per_class_f1": {
            activity: float(f1[label])
            for label, activity in zip(SHARED_LABELS, SHARED_ACTIVITIES)
        },
        "per_class_precision": {
            activity: float(precision[label])
            for label, activity in zip(SHARED_LABELS, SHARED_ACTIVITIES)
        },
        "per_class_recall": {
            activity: float(recall[label])
            for label, activity in zip(SHARED_LABELS, SHARED_ACTIVITIES)
        },
        "per_class_support": {
            activity: int(support[label])
            for label, activity in zip(SHARED_LABELS, SHARED_ACTIVITIES)
        },
        "confusion_matrix": cm.tolist(),
        "confusion_labels": list(config.ACTIVITIES),
        "laying_pred_count": lay_count,
        "laying_pred_rate": float(lay_count / len(y_true)) if len(y_true) else 0.0,
        "laying_pred_by_true_class": lay_by_true,
    }


MERGED_ACTIVITIES = (
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING+STANDING",
)
MERGED_TRUE_LABELS = (0, 1, 2, 3)
MERGED_PRED_LABELS = (0, 1, 2, 3, LAYING_INDEX)
MERGED_PRED_LABEL_NAMES = MERGED_ACTIVITIES + ("LAYING",)


def merge_sitting_standing(labels: np.ndarray) -> np.ndarray:
    """Merge STANDING (4) into SITTING (3); keep LAYING (5) untouched."""
    arr = np.asarray(labels, dtype=np.int64).copy()
    arr[arr == config.STANDING_INDEX] = config.SITTING_INDEX
    return arr


def merged_static_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Four-class metrics with SITTING and STANDING merged.

    True labels are the five shared classes (0-4); true LAYING is not allowed.
    Predictions come from the unmasked six-output models.  STANDING
    predictions are merged into SITTING; predictions of LAYING (5) remain
    errors and are reported as an extra confusion-matrix column.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred lengths differ")
    if np.any((y_true < 0) | (y_true > config.STANDING_INDEX)):
        raise ValueError("y_true must contain only the five shared class labels")
    if np.any((y_pred < 0) | (y_pred >= config.NUM_CLASSES)):
        raise ValueError("y_pred contains labels outside 0-5")
    true_m = merge_sitting_standing(y_true)
    pred_m = merge_sitting_standing(y_pred)
    labels = list(MERGED_TRUE_LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        true_m, pred_m, labels=labels, zero_division=0
    )
    cm = np.zeros((len(MERGED_TRUE_LABELS), len(MERGED_PRED_LABELS)), dtype=np.int64)
    for ti, true_label in enumerate(MERGED_TRUE_LABELS):
        true_mask = true_m == true_label
        for pj, pred_label in enumerate(MERGED_PRED_LABELS):
            cm[ti, pj] = int(np.sum(true_mask & (pred_m == pred_label)))
    lay_pred = pred_m == LAYING_INDEX
    lay_count = int(lay_pred.sum())
    lay_by_true = {
        activity: int(
            np.sum((true_m == label) & (pred_m == LAYING_INDEX))
        )
        for label, activity in zip(MERGED_TRUE_LABELS, MERGED_ACTIVITIES)
    }
    return {
        "n_windows": int(len(true_m)),
        "labels": list(MERGED_ACTIVITIES),
        "prediction_labels": list(MERGED_PRED_LABEL_NAMES),
        "accuracy": float(accuracy_score(true_m, pred_m)),
        "macro_f1": float(
            f1_score(
                true_m,
                pred_m,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "merged_static_precision": float(precision[config.SITTING_INDEX]),
        "merged_static_recall": float(recall[config.SITTING_INDEX]),
        "merged_static_f1": float(f1[config.SITTING_INDEX]),
        "per_class_f1": {
            name: float(f1[label])
            for label, name in zip(MERGED_TRUE_LABELS, MERGED_ACTIVITIES)
        },
        "per_class_precision": {
            name: float(precision[label])
            for label, name in zip(MERGED_TRUE_LABELS, MERGED_ACTIVITIES)
        },
        "per_class_recall": {
            name: float(recall[label])
            for label, name in zip(MERGED_TRUE_LABELS, MERGED_ACTIVITIES)
        },
        "per_class_support": {
            name: int(support[label])
            for label, name in zip(MERGED_TRUE_LABELS, MERGED_ACTIVITIES)
        },
        "confusion_matrix": cm.tolist(),
        "confusion_labels": list(MERGED_ACTIVITIES),
        "confusion_prediction_labels": list(MERGED_PRED_LABEL_NAMES),
        "laying_pred_count": lay_count,
        "laying_pred_rate": float(lay_count / len(true_m)) if len(true_m) else 0.0,
        "laying_pred_by_true_class": lay_by_true,
    }


def per_subject_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subjects: np.ndarray,
) -> list[dict]:
    """Return the shared-class metrics for each subject separately."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    subjects = np.asarray(subjects, dtype=np.int64)
    rows = []
    for subject in sorted(int(v) for v in np.unique(subjects)):
        mask = subjects == subject
        m = shared_classification_metrics(y_true[mask], y_pred[mask])
        rows.append(
            {
                "subject": subject,
                "n_windows": m["n_windows"],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "static_macro_f1": m["static_macro_f1"],
                "sitting_f1": m["sitting_f1"],
                "standing_f1": m["standing_f1"],
                "laying_pred_count": m["laying_pred_count"],
                "laying_pred_rate": m["laying_pred_rate"],
            }
        )
    return rows
