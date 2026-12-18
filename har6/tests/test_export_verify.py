"""Flatbuffer gates and int8 conversion for the exported graphs."""

from __future__ import annotations

import numpy as np
import pytest

from har6 import config, data, export, models, train, verify


@pytest.fixture(scope="module")
def tcn_bytes():
    """Float32 and int8 exports of an untrained dilated TCN."""
    split = data.prepare(use_validation=True, seed=config.SWEEP_SEED)
    train.set_seed(0)
    model = models.build_model("dilated_tcn", use_stats=True)
    inference = train.make_inference_model(model)
    cal = split.calibration_indices[:32]
    return {
        "float32": export.convert_float32(inference),
        "int8": export.convert_int8(
            inference, split.X_train[cal], split.S_train[cal]
        ),
        "model": inference,
        "split": split,
    }


def test_tcn_float32_dilates_time_axis(tcn_bytes):
    desc = verify.verify_model(
        tcn_bytes["float32"], "dilated_tcn", "float32"
    )
    assert desc["conv_dilations"]
    assert {h for h, _ in desc["conv_dilations"]} == {1}
    assert {2, 4, 8, 16}.issubset({w for _, w in desc["conv_dilations"]})
    assert "SPACE_TO_BATCH_ND" not in desc["ops"]
    assert "BATCH_TO_SPACE_ND" not in desc["ops"]


def test_tcn_int8_is_fully_integer(tcn_bytes):
    desc = verify.verify_model(tcn_bytes["int8"], "dilated_tcn", "int8")
    assert all(item["dtype"] == "int8" for item in desc["inputs"])
    assert all(item["dtype"] == "int8" for item in desc["outputs"])
    assert {2, 4, 8, 16}.issubset({w for _, w in desc["conv_dilations"]})


def test_int8_is_smaller_than_float32(tcn_bytes):
    assert len(tcn_bytes["int8"]) < len(tcn_bytes["float32"])


def test_ms_dws_tcn_dilates_only_the_depthwise_time_axis():
    model = models.build_model("ms_dws_tcn", use_stats=False)
    blob = export.convert_float32(train.make_inference_model(model))
    desc = verify.verify_model(blob, "ms_dws_tcn", "float32")
    assert desc["depthwise_dilations"]
    assert {h for h, _ in desc["depthwise_dilations"]} == {1}
    assert {2, 4, 8, 16}.issubset(
        {w for _, w in desc["depthwise_dilations"]}
    )
    # Every dense convolution is a unit-dilation stem or 1x1 pointwise.
    assert all(pair == (1, 1) for pair in desc["conv_dilations"])
    assert "SPACE_TO_BATCH_ND" not in desc["ops"]
    assert "BATCH_TO_SPACE_ND" not in desc["ops"]
    assert desc["macs"] > 0


def test_dense_models_have_no_dilation():
    model = models.build_model("dws_cnn", use_stats=False)
    blob = export.convert_float32(train.make_inference_model(model))
    desc = verify.verify_model(blob, "dws_cnn", "float32")
    assert all(pair == (1, 1) for pair in desc["conv_dilations"])
    assert "SPACE_TO_BATCH_ND" not in desc["ops"]


def test_activation_arena_excludes_weight_buffers(tcn_bytes):
    desc = verify.verify_model(tcn_bytes["float32"], "dilated_tcn", "float32")
    assert desc["activation_bytes"] > 0
    assert desc["constant_bytes"] > 0
    assert desc["activation_bytes"] + desc["constant_bytes"] > desc[
        "activation_bytes"
    ]
    # The arena covers activations, not weights, so it must stay below the
    # total weight footprint plus activations.
    assert desc["arena_estimate_bytes"] < (
        desc["activation_bytes"] + desc["constant_bytes"]
    )


def test_int8_matches_float32_probabilities(tcn_bytes):
    split = tcn_bytes["split"]
    n = 32
    X = split.X_train[:n]
    S = split.S_train[:n]
    probs_f32 = export.predict(tcn_bytes["float32"], X, S)
    probs_i8 = export.predict(tcn_bytes["int8"], X, S)
    assert probs_f32.shape == probs_i8.shape == (n, config.NUM_CLASSES)
    np.testing.assert_allclose(probs_f32.sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(probs_i8.sum(axis=1), 1.0, atol=1e-2)
    assert np.abs(probs_f32 - probs_i8).mean() < 0.1


def test_quantisation_round_trip():
    detail = {"dtype": np.int8, "quantization": (0.02, -7)}
    array = np.linspace(-1.0, 1.0, 11, dtype=np.float32)
    quantised = export._quantize(array, detail)
    assert quantised.dtype == np.int8
    restored = export._dequantize(quantised, detail)
    assert np.abs(restored - array).max() <= 0.01 + 1e-6


def test_predict_rejects_missing_stats():
    split = data.prepare(use_validation=True, seed=config.SWEEP_SEED)
    model = models.build_model("dws_cnn", use_stats=True)
    blob = export.convert_float32(train.make_inference_model(model))
    with pytest.raises(ValueError):
        export.predict(blob, split.X_train[:2], None)


def test_verify_all_reports_failures(tmp_path):
    blob = b"not a tflite file"
    (tmp_path / "dws_cnn").mkdir()
    (tmp_path / "dws_cnn" / "float32.tflite").write_bytes(blob)
    checked, failures = verify.verify_all(tmp_path)
    assert not checked
    assert len(failures) == 1
