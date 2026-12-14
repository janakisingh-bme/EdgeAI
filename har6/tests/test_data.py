"""Subject splits, scaler isolation and the statistics branch."""

from __future__ import annotations

import numpy as np
import pytest

from har6 import config, data


@pytest.fixture(scope="module")
def validation_split():
    return data.prepare(use_validation=True, seed=config.SWEEP_SEED)


def test_raw_shapes_and_labels():
    raw = data.load_raw()
    assert raw["X_train"].shape == (7352, 128, 6)
    assert raw["X_test"].shape == (2947, 128, 6)
    assert raw["X_train"].dtype == np.float32
    assert set(np.unique(raw["y_train"])) == set(range(6))
    assert set(np.unique(raw["y_test"])) == set(range(6))
    assert len(np.unique(raw["subj_train"])) == 21
    assert len(np.unique(raw["subj_test"])) == 9


def test_validation_split_is_subject_disjoint(validation_split):
    split = validation_split
    raw = data.load_raw()
    all_train_subjects = {int(v) for v in np.unique(raw["subj_train"])}
    assert len(split.train_subjects) == 21 - config.VAL_SUBJECTS
    assert len(split.val_subjects) == config.VAL_SUBJECTS
    assert not set(split.train_subjects) & set(split.val_subjects)
    assert set(split.train_subjects) | set(split.val_subjects) == all_train_subjects


def test_validation_rows_cover_every_train_window(validation_split):
    split = validation_split
    assert len(split.y_train) + len(split.y_val) == 7352
    assert len(split.X_train) == len(split.y_train)
    assert len(split.X_val) == len(split.y_val)
    assert set(np.unique(split.subj_train)) == set(split.train_subjects)
    assert set(np.unique(split.subj_val)) == set(split.val_subjects)


def test_test_set_is_untouched_by_split(validation_split):
    split = validation_split
    assert len(split.y_test) == 2947
    assert len(np.unique(split.subj_test)) == 9
    assert not set(np.unique(split.subj_test)) & set(split.train_subjects)
    assert not set(np.unique(split.subj_test)) & set(split.val_subjects)


def test_scalers_are_fit_on_training_subjects_only(validation_split):
    split = validation_split
    raw = data.load_raw()
    mask = np.isin(raw["subj_train"], split.train_subjects)
    fit_rows = raw["X_train"][mask].reshape(-1, 6)
    expected_mean = fit_rows.mean(axis=0, dtype=np.float64)
    np.testing.assert_allclose(split.signal_mean, expected_mean, rtol=1e-6, atol=1e-6)
    expected_scale = fit_rows.std(axis=0, dtype=np.float64)
    np.testing.assert_allclose(split.signal_scale, expected_scale, rtol=1e-6, atol=1e-6)
    # The transform is the identity on the fitting population, up to float32.
    np.testing.assert_allclose(
        split.X_train.reshape(-1, 6).mean(axis=0, dtype=np.float64), 0.0, atol=1e-5
    )
    np.testing.assert_allclose(
        split.X_train.reshape(-1, 6).std(axis=0, dtype=np.float64), 1.0, atol=1e-4
    )


def test_stats_branch_is_standardised(validation_split):
    split = validation_split
    assert split.S_train.shape == (len(split.y_train), config.STATS_DIM)
    np.testing.assert_allclose(split.S_train.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(split.S_train.std(axis=0), 1.0, atol=1e-4)


def test_compute_stats_matches_numpy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 128, 6)).astype(np.float32)
    stats = data.compute_stats(X)
    assert stats.shape == (5, 12)
    np.testing.assert_allclose(stats[:, :6], X.mean(axis=1), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(stats[:, 6:], X.std(axis=1), rtol=1e-5, atol=1e-6)


def test_calibration_subset_is_stratified(validation_split):
    split = validation_split
    idx = split.calibration_indices
    assert len(idx) == config.CALIBRATION_WINDOWS
    assert len(np.unique(idx)) == len(idx)
    assert idx.min() >= 0 and idx.max() < len(split.y_train)
    y_cal = split.y_train[idx]
    expected = np.bincount(split.y_train, minlength=6) / len(split.y_train) * len(idx)
    observed = np.bincount(y_cal, minlength=6)
    assert np.all(np.abs(observed - expected) <= 2.0)


def test_no_validation_keeps_all_training_subjects():
    split = data.prepare(use_validation=False)
    assert len(split.train_subjects) == 21
    assert split.val_subjects == []
    assert split.X_val is None and split.S_val is None and split.y_val is None
    assert len(split.y_train) == 7352


def test_manifest_is_json_serialisable(validation_split):
    import json

    payload = data.manifest(validation_split, True)
    text = json.dumps(payload)
    assert len(text) > 100
    assert payload["n_train"] + payload["n_val"] == 7352
    assert payload["num_classes"] == 6
