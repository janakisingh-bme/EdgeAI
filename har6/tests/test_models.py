"""Architecture shapes, parameter budget and the TCN receptive field."""

from __future__ import annotations

import numpy as np
import pytest

from har6 import config, models


@pytest.mark.parametrize("name", config.ALL_MODEL_NAMES)
@pytest.mark.parametrize("use_stats", [False, True])
def test_models_build_under_budget(name, use_stats):
    model = models.build_model(name, use_stats=use_stats)
    assert model.count_params() < config.PARAM_LIMIT
    assert model.output_shape == (None, config.NUM_CLASSES)
    inputs = model.inputs
    if use_stats:
        assert len(inputs) == 2
        assert tuple(inputs[0].shape) == (None, 128, 6)
        assert tuple(inputs[1].shape) == (None, config.STATS_DIM)
    else:
        assert len(inputs) == 1
        assert tuple(inputs[0].shape) == (None, 128, 6)


@pytest.mark.parametrize("name", config.ALL_MODEL_NAMES)
def test_stats_branch_adds_the_same_parameters(name):
    plain = models.build_model(name, use_stats=False).count_params()
    stats = models.build_model(name, use_stats=True).count_params()
    # 12 extra inputs into the 64-unit head.
    assert stats - plain == config.STATS_DIM * 64


def test_tcn_receptive_field_covers_the_window():
    assert models.tcn_receptive_field() == 129
    assert models.tcn_receptive_field() >= config.WINDOW_LENGTH


def test_ms_dws_tcn_receptive_field_matches_the_tcn():
    # The depthwise milestone uses one dilated tap-ladder per block instead of
    # two dense convolutions, so it needs kernel 5 to cover the window.
    assert models.ms_dws_receptive_field() == models.tcn_receptive_field()
    assert models.ms_dws_receptive_field() >= config.WINDOW_LENGTH


def test_dilated_layer_shape_and_weights():
    import tensorflow as tf

    layer = models.DilatedConv1D(filters=7, kernel_size=3, dilation=4)
    x = tf.zeros((2, config.WINDOW_LENGTH, 5))
    y = layer(x)
    assert tuple(y.shape) == (2, config.WINDOW_LENGTH, 7)
    assert tuple(layer.kernel.shape) == (1, 3, 5, 7)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        models.build_model("transformer")
