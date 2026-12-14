"""Classification metrics, SITTING/STANDING focus, McNemar and bias fitting."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy.stats import binomtest, t as student_t
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from . import config


def static_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(
        f1_score(
            y_true,
            y_pred,
            labels=[config.SITTING_INDEX, config.STANDING_INDEX],
            average="macro",
            zero_division=0,
        )
    )


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(config.NUM_CLASSES))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "static_macro_f1": static_macro_f1(y_true, y_pred),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "per_class_support": support.tolist(),
        "sitting_precision": float(precision[config.SITTING_INDEX]),
        "sitting_recall": float(recall[config.SITTING_INDEX]),
        "sitting_f1": float(f1[config.SITTING_INDEX]),
        "standing_precision": float(precision[config.STANDING_INDEX]),
        "standing_recall": float(recall[config.STANDING_INDEX]),
        "standing_f1": float(f1[config.STANDING_INDEX]),
        "sitting_to_standing": int(cm[config.SITTING_INDEX, config.STANDING_INDEX]),
        "standing_to_sitting": int(cm[config.STANDING_INDEX, config.SITTING_INDEX]),
        "confusion_matrix": cm.tolist(),
    }


def mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact McNemar test for paired predictions."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b01 = int(np.sum(correct_a & ~correct_b))
    b10 = int(np.sum(~correct_a & correct_b))
    n = b01 + b10
    p_value = 1.0 if n == 0 else float(binomtest(min(b01, b10), n, 0.5).pvalue)
    return {
        "a_correct_b_wrong": b01,
        "a_wrong_b_correct": b10,
        "discordant": n,
        "p_value": p_value,
    }


def summary_stats(values: Iterable[float]) -> dict:
    arr = np.asarray(list(values), dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    if n <= 1:
        std = 0.0
        ci_low = ci_high = mean
    else:
        std = float(arr.std(ddof=1))
        sem = std / np.sqrt(n)
        half = float(student_t.ppf(0.975, n - 1) * sem)
        ci_low, ci_high = mean - half, mean + half
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
    }


def _bias_score(y_true: np.ndarray, logits: np.ndarray) -> float:
    pred = logits.argmax(axis=1)
    return static_macro_f1(y_true, pred) + 0.25 * float(
        f1_score(y_true, pred, average="macro", zero_division=0)
    )


def fit_bias(
    logits: np.ndarray,
    y_true: np.ndarray,
    grid: np.ndarray | None = None,
    passes: int = 2,
    min_gain: float = 0.002,
    max_accuracy_drop: float = 0.005,
    classes: Sequence[int] | None = None,
) -> np.ndarray:
    """Coordinate-ascent per-class logit bias on validation data only.

    ``classes`` restricts which logits may move.  The benchmark only fits
    SITTING and STANDING so that the improved variant tests the posture
    decision boundary rather than a generic class prior: an unconstrained fit
    mostly rebalances WALKING against WALKING_DOWNSTAIRS, which would inflate
    accuracy without touching the question under study.
    """
    if grid is None:
        grid = np.arange(-1.5, 1.51, 0.1, dtype=np.float32)
    logits = np.asarray(logits, dtype=np.float32)
    bias = np.zeros(config.NUM_CLASSES, dtype=np.float32)
    active = (
        list(range(config.NUM_CLASSES))
        if classes is None
        else sorted({int(c) for c in classes})
    )
    for cls in active:
        if not 0 <= cls < config.NUM_CLASSES:
            raise ValueError(f"bias class {cls} is out of range")
    base_acc = float((logits.argmax(axis=1) == y_true).mean())
    base_score = _bias_score(y_true, logits)
    best_bias = bias.copy()
    best_score = base_score

    for _ in range(passes):
        for cls in active:
            current = float(bias[cls])
            local_best = current
            local_score = _bias_score(y_true, logits + bias)
            for value in grid:
                bias[cls] = value
                shifted = logits + bias
                acc = float((shifted.argmax(axis=1) == y_true).mean())
                if acc < base_acc - max_accuracy_drop:
                    continue
                score = _bias_score(y_true, shifted)
                if score > local_score + 1e-9:
                    local_score = score
                    local_best = float(value)
            bias[cls] = local_best
        current_score = _bias_score(y_true, logits + bias)
        if current_score > best_score + 1e-9:
            best_score = current_score
            best_bias = bias.copy()

    if best_score - base_score < min_gain:
        return np.zeros(config.NUM_CLASSES, dtype=np.float32)
    return best_bias.astype(np.float32)


def fit_bias_cv(
    logits: np.ndarray,
    y_true: np.ndarray,
    groups: np.ndarray,
    classes: Sequence[int] | None = None,
    grid: np.ndarray | None = None,
    passes: int = 2,
    max_accuracy_drop: float = 0.005,
    min_mean_gain: float = 0.002,
    max_holdout_drop: float = 0.002,
) -> tuple[np.ndarray, dict]:
    """Fit the posture bias only if it transfers between validation subjects.

    A bias fitted and scored on the same four subjects is circular: it can fit
    subject-specific sensor offsets and look excellent while being wrong for
    anyone else.  This holds one validation subject out at a time, fits the
    bias on the remaining three and measures the held-out gain.  The bias is
    accepted only when the mean held-out gain clears ``min_mean_gain`` and no
    held-out subject loses more than ``max_holdout_drop``.
    """
    groups = np.asarray(groups)
    subjects = sorted({int(g) for g in np.unique(groups)})
    if len(subjects) < 2:
        raise ValueError("fit_bias_cv needs at least two validation subjects")

    folds = []
    for subject in subjects:
        fit_mask = groups != subject
        hold_mask = groups == subject
        fold_bias = fit_bias(
            logits[fit_mask],
            y_true[fit_mask],
            grid=grid,
            passes=passes,
            min_gain=-1.0,  # always return the vector the rule would pick
            max_accuracy_drop=max_accuracy_drop,
            classes=classes,
        )
        before = _bias_score(y_true[hold_mask], logits[hold_mask])
        after = _bias_score(y_true[hold_mask], logits[hold_mask] + fold_bias)
        folds.append(
            {
                "subject": subject,
                "train_subjects": [
                    s for s in subjects if s != subject
                ],
                "bias": fold_bias.tolist(),
                "holdout_gain": float(after - before),
            }
        )

    gains = np.asarray([fold["holdout_gain"] for fold in folds], dtype=np.float64)
    mean_gain = float(gains.mean())
    worst_gain = float(gains.min())
    accepted = bool(mean_gain >= min_mean_gain and worst_gain >= -max_holdout_drop)

    bias = np.zeros(config.NUM_CLASSES, dtype=np.float32)
    if accepted:
        bias = fit_bias(
            logits,
            y_true,
            grid=grid,
            passes=passes,
            min_gain=min_mean_gain,
            max_accuracy_drop=max_accuracy_drop,
            classes=classes,
        )

    details = {
        "accepted": accepted,
        "bias": bias.tolist(),
        "classes": None if classes is None else [int(c) for c in classes],
        "rule": (
            "accept only if mean leave-one-subject-out gain >= "
            f"{min_mean_gain} and worst held-out subject >= -{max_holdout_drop}"
        ),
        "mean_holdout_gain": mean_gain,
        "worst_holdout_gain": worst_gain,
        "folds": folds,
    }
    return bias, details
