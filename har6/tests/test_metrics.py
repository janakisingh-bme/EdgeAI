"""Metric definitions, paired testing and validation-only bias fitting."""

from __future__ import annotations

import numpy as np
import pytest

from har6 import config, metrics


def _one_hot_logits(y: np.ndarray, scale: float = 4.0) -> np.ndarray:
    logits = np.zeros((len(y), config.NUM_CLASSES), dtype=np.float32)
    logits[np.arange(len(y)), y] = scale
    return logits


def test_confusion_focus_metrics():
    y_true = np.array([3, 3, 4, 4, 0])
    y_pred = np.array([3, 4, 4, 4, 0])
    m = metrics.classification_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["sitting_to_standing"] == 1
    assert m["standing_to_sitting"] == 0
    assert m["sitting_recall"] == pytest.approx(0.5)
    assert m["standing_recall"] == pytest.approx(1.0)
    # SITTING: P=1, R=1/2 -> F1=2/3.  STANDING: P=2/3, R=1 -> F1=4/5.
    assert m["static_macro_f1"] == pytest.approx(0.5 * (2 / 3 + 4 / 5))
    assert len(m["confusion_matrix"]) == config.NUM_CLASSES


def test_perfect_predictions():
    y = np.repeat(np.arange(6), 10)
    m = metrics.classification_metrics(y, y)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["static_macro_f1"] == 1.0


def test_mcnemar_counts_discordant_pairs():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    a = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    b = np.array([0, 0, 1, 1, 1, 1, 1, 1])
    out = metrics.mcnemar(y, a, b)
    assert out["a_correct_b_wrong"] == 1
    assert out["a_wrong_b_correct"] == 1
    assert out["discordant"] == 2
    assert 0.0 <= out["p_value"] <= 1.0


def test_mcnemar_is_one_when_identical():
    y = np.arange(6)
    out = metrics.mcnemar(y, y, y)
    assert out["discordant"] == 0
    assert out["p_value"] == 1.0


def test_summary_stats_ci_brackets_the_mean():
    stats = metrics.summary_stats([0.9, 0.91, 0.89, 0.92, 0.88])
    assert stats["n"] == 5
    assert stats["ci95_low"] < stats["mean"] < stats["ci95_high"]
    assert stats["min"] <= stats["mean"] <= stats["max"]
    single = metrics.summary_stats([0.5])
    assert single["std"] == 0.0
    assert single["ci95_low"] == single["ci95_high"] == 0.5


def test_class_weight_only_touches_sitting_and_standing():
    from har6 import train

    cw = train.class_weight_dict(1.25)
    assert cw[config.SITTING_INDEX] == 1.25
    assert cw[config.STANDING_INDEX] == 1.25
    for cls in range(config.NUM_CLASSES):
        if cls not in (config.SITTING_INDEX, config.STANDING_INDEX):
            assert cw[cls] == 1.0


def test_fit_bias_recovers_under_predicted_sitting():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 6, size=900)
    logits = _one_hot_logits(y)
    # Suppress SITTING and STANDING so that sitters leak into STANDING.
    logits[:, config.SITTING_INDEX] -= 1.2
    logits[:, config.STANDING_INDEX] -= 0.2
    logits += rng.normal(scale=0.35, size=logits.shape).astype(np.float32)

    before = metrics.classification_metrics(y, logits.argmax(axis=1))
    bias = metrics.fit_bias(logits, y)
    after = metrics.classification_metrics(y, (logits + bias).argmax(axis=1))

    assert bias.shape == (config.NUM_CLASSES,)
    assert after["static_macro_f1"] >= before["static_macro_f1"]
    assert after["accuracy"] >= before["accuracy"] - 0.005


def test_fit_bias_returns_zero_when_it_cannot_help():
    y = np.repeat(np.arange(6), 60)
    logits = _one_hot_logits(y, scale=12.0)
    bias = metrics.fit_bias(logits, y)
    assert np.allclose(bias, 0.0)


def test_restricted_bias_leaves_other_classes_untouched():
    rng = np.random.default_rng(11)
    y = rng.integers(0, 6, size=900)
    logits = _one_hot_logits(y)
    # Wipe WALKING's evidence and weaken SITTING so an unconstrained fit would
    # want to move both.
    logits[:, 0] = 0.0
    logits[:, config.SITTING_INDEX] -= 0.8
    logits += rng.normal(scale=0.2, size=logits.shape).astype(np.float32)

    restricted = metrics.fit_bias(logits, y, classes=config.BIAS_CLASSES)
    untouched = [i for i in range(config.NUM_CLASSES) if i not in config.BIAS_CLASSES]
    assert np.allclose(restricted[untouched], 0.0)

    unconstrained = metrics.fit_bias(logits, y)
    assert unconstrained[0] > 0.0
    assert np.abs(restricted[config.SITTING_INDEX]) <= 1.5


def test_bias_class_out_of_range_is_rejected():
    y = np.arange(6)
    logits = _one_hot_logits(y)
    with pytest.raises(ValueError):
        metrics.fit_bias(logits, y, classes=(3, 9))


def test_cv_bias_accepts_a_shared_offset():
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(4), 300)
    y = rng.integers(0, 6, size=len(groups))
    logits = _one_hot_logits(y)
    # Every subject under-scores SITTING by the same amount, enough that
    # sitters are misclassified until the bias is applied.
    logits[:, config.SITTING_INDEX] -= 4.5
    logits += rng.normal(scale=0.5, size=logits.shape).astype(np.float32)

    bias, details = metrics.fit_bias_cv(
        logits, y, groups, classes=config.BIAS_CLASSES
    )
    assert details["accepted"]
    assert bias[config.SITTING_INDEX] > 0
    assert len(details["folds"]) == 4
    assert details["mean_holdout_gain"] >= 0.002


def test_cv_bias_rejects_a_subject_specific_offset():
    rng = np.random.default_rng(4)
    groups = np.repeat(np.arange(4), 300)
    y = rng.integers(0, 6, size=len(groups))
    logits = _one_hot_logits(y)
    # Subjects disagree about which posture is under-scored, so a bias learnt
    # from three of them is wrong for the fourth.
    logits[groups % 2 == 0, config.SITTING_INDEX] -= 4.5
    logits[groups % 2 == 1, config.STANDING_INDEX] -= 4.5
    logits += rng.normal(scale=0.5, size=logits.shape).astype(np.float32)

    bias, details = metrics.fit_bias_cv(
        logits, y, groups, classes=config.BIAS_CLASSES
    )
    assert not details["accepted"]
    assert np.allclose(bias, 0.0)
    assert details["worst_holdout_gain"] <= 0.0
