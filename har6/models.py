"""Four compact HAR architectures.

The dilated TCN deliberately uses an explicit Conv2D with dilation on the
**time axis** (W) and a singleton height axis (H).  Keras Conv1D(dilation_rate)
is not used because it exports through SPACE_TO_BATCH_ND/BATCH_TO_SPACE_ND,
which is unnecessary and hostile to the int8 TFLM path.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model

from . import config


class DilatedConv1D(layers.Layer):
    """1-D convolution with native TFLite dilation on the time axis.

    Input  : (batch, time, channels)
    Kernel : (1, kernel_size, channels, filters)
    Output : (batch, time, filters)

    The temporary 4-D view has H=1, W=time, C=channels.  Dilation is applied to
    W (time), never to the singleton H axis.
    """

    def __init__(self, filters: int, kernel_size: int, dilation: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.filters = int(filters)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)

    def build(self, input_shape):
        in_channels = int(input_shape[-1])
        self.kernel = self.add_weight(
            name="kernel",
            shape=(1, self.kernel_size, in_channels, self.filters),
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, inputs):
        x = tf.expand_dims(inputs, axis=1)  # (B, 1, T, C)
        x = tf.nn.conv2d(
            x,
            self.kernel,
            strides=(1, 1, 1, 1),
            padding="SAME",
            dilations=(1, 1, self.dilation, 1),  # W = time
        )
        return tf.squeeze(x, axis=1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            filters=self.filters,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
        )
        return cfg


def tcn_receptive_field() -> int:
    """Analytic receptive field of the default TCN in samples.

    The stem adds (k-1)*1 = 2, every residual block adds two convolutions of
    (k-1)*d = 2d each, and the final convolution adds 2.
    """
    stem = 2
    blocks = sum(2 * 2 * d for d in (1, 2, 4, 8, 16))
    final = 2
    return 1 + stem + blocks + final


def _signal_inputs(use_stats: bool):
    signal = layers.Input(
        shape=(config.WINDOW_LENGTH, config.NUM_CHANNELS), name="signal"
    )
    if not use_stats:
        return signal, None
    stats = layers.Input(shape=(config.STATS_DIM,), name="stats")
    return signal, stats


def _se_block(x, ratio: int = 4):
    channels = int(x.shape[-1])
    s = layers.GlobalAveragePooling1D()(x)
    s = layers.Dense(max(channels // ratio, 4), activation="relu")(s)
    s = layers.Dense(channels, activation="sigmoid")(s)
    s = layers.Reshape((1, channels))(s)
    return layers.Multiply()([x, s])


def _head(x, stats, dropout: float = config.DROPOUT):
    if stats is not None:
        x = layers.Concatenate(name="fuse_stats")([x, stats])
    x = layers.Dropout(dropout, name="head_dropout")(x)
    x = layers.Dense(64, activation="relu", name="head_dense")(x)
    return layers.Dense(config.NUM_CLASSES, name="logits")(x)


def build_dws_cnn(use_stats: bool = False):
    signal, stats = _signal_inputs(use_stats)
    x = layers.SeparableConv1D(32, kernel_size=5, padding="same", use_bias=False)(
        signal
    )
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.SeparableConv1D(64, kernel_size=5, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.SeparableConv1D(64, kernel_size=3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    out = _head(x, stats)
    return Model([signal, stats] if stats is not None else signal, out, name="dws_cnn")


def build_res_se_cnn(use_stats: bool = False):
    signal, stats = _signal_inputs(use_stats)
    x = layers.Conv1D(32, kernel_size=5, padding="same", use_bias=False)(signal)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = _se_block(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    shortcut = layers.Conv1D(64, kernel_size=1, padding="same", use_bias=False)(x)
    shortcut = layers.BatchNormalization()(shortcut)

    residual = layers.SeparableConv1D(
        64, kernel_size=3, padding="same", use_bias=False
    )(x)
    residual = layers.BatchNormalization()(residual)
    residual = layers.Activation("relu")(residual)
    residual = layers.SeparableConv1D(
        64, kernel_size=3, padding="same", use_bias=False
    )(residual)
    residual = layers.BatchNormalization()(residual)
    residual = _se_block(residual)

    x = layers.Add()([shortcut, residual])
    x = layers.Activation("relu")(x)
    x = layers.Concatenate()(
        [layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)]
    )
    out = _head(x, stats)
    return Model(
        [signal, stats] if stats is not None else signal, out, name="res_se_cnn"
    )


def build_cnn_gru(use_stats: bool = False):
    signal, stats = _signal_inputs(use_stats)
    x = layers.Conv1D(32, kernel_size=5, padding="same", use_bias=False)(signal)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    # Four recurrent steps: keeps the unrolled int8 graph compact.
    x = layers.MaxPooling1D(pool_size=32)(x)
    x = layers.GRU(64, unroll=True, reset_after=True)(x)
    out = _head(x, stats)
    return Model([signal, stats] if stats is not None else signal, out, name="cnn_gru")


def _tcn_block(x, filters: int, dilation: int):
    shortcut = x
    x = DilatedConv1D(filters, 3, dilation)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = DilatedConv1D(filters, 3, dilation)(x)
    x = layers.BatchNormalization()(x)
    if int(shortcut.shape[-1]) != filters:
        shortcut = layers.Conv1D(filters, 1, padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([shortcut, x])
    x = layers.Activation("relu")(x)
    return x


def build_dilated_tcn(use_stats: bool = False):
    signal, stats = _signal_inputs(use_stats)
    x = DilatedConv1D(16, 3, 1)(signal)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    for filters, dilation in zip((16, 24, 24, 32, 32), (1, 2, 4, 8, 16)):
        x = _tcn_block(x, filters, dilation)
    x = DilatedConv1D(16, 3, 1)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    out = _head(x, stats)
    return Model(
        [signal, stats] if stats is not None else signal, out, name="dilated_tcn"
    )


MODEL_BUILDERS = {
    "dws_cnn": build_dws_cnn,
    "res_se_cnn": build_res_se_cnn,
    "cnn_gru": build_cnn_gru,
    "dilated_tcn": build_dilated_tcn,
}


def build_model(name: str, use_stats: bool = False):
    if name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODEL_BUILDERS)}")
    model = MODEL_BUILDERS[name](use_stats=use_stats)
    params = int(model.count_params())
    if params >= config.PARAM_LIMIT:
        raise ValueError(
            f"{name} has {params} params; limit is < {config.PARAM_LIMIT}."
        )
    return model
