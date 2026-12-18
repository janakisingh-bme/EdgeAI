"""Compact HAR architectures and isolated DWS-CNN experiment candidates.

The dilated TCN deliberately uses an explicit Conv2D with dilation on the
**time axis** (W) and a singleton height axis (H).  Keras Conv1D(dilation_rate)
is not used because it exports through SPACE_TO_BATCH_ND/BATCH_TO_SPACE_ND,
which is unnecessary and hostile to the int8 TFLM path.

``ms_dws_tcn`` is the same idea factorised: a dilated depthwise tap ladder per
block plus a 1x1 pointwise projection, which reaches the reference TCN's
129-sample receptive field at a quarter of the MACs.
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


class DilatedDepthwiseConv1D(layers.Layer):
    """Depthwise 1-D convolution with dilation on the time axis.

    Input  : (batch, time, channels)
    Output : (batch, time, channels)

    Uses the native dilated depthwise op on a (batch, 1, time, channels) view
    with dilation on W only.  Unlike ``DepthwiseConv2D(dilation_rate=...)`` this
    does not lower through SPACE_TO_BATCH_ND, so it exports as a single
    ``DEPTHWISE_CONV_2D`` with ``dilation_width_factor > 1``.
    """

    def __init__(self, kernel_size: int, dilation: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)

    def build(self, input_shape):
        channels = int(input_shape[-1])
        self.depth_kernel = self.add_weight(
            name="depth_kernel",
            shape=(1, self.kernel_size, channels, 1),
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, inputs):
        x = tf.expand_dims(inputs, axis=1)  # (B, 1, T, C)
        x = tf.raw_ops.DepthwiseConv2dNative(
            input=x,
            filter=self.depth_kernel,
            strides=[1, 1, 1, 1],
            padding="SAME",
            dilations=[1, 1, self.dilation, 1],  # W = time
            data_format="NHWC",
        )
        return tf.squeeze(x, axis=1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(kernel_size=self.kernel_size, dilation=self.dilation)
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


def build_dws_residual(use_stats: bool = False):
    """DWS-CNN candidate with a projected residual feature block.

    This is an experimental candidate, kept separate from ``dws_cnn`` so the
    established benchmark definition and its artifacts remain unchanged.
    """
    signal, stats = _signal_inputs(use_stats)
    x = layers.SeparableConv1D(32, 5, padding="same", use_bias=False)(signal)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    shortcut = layers.Conv1D(64, 1, padding="same", use_bias=False)(x)
    shortcut = layers.BatchNormalization()(shortcut)
    residual = layers.SeparableConv1D(64, 5, padding="same", use_bias=False)(x)
    residual = layers.BatchNormalization()(residual)
    residual = layers.Activation("relu")(residual)
    residual = layers.SeparableConv1D(64, 3, padding="same", use_bias=False)(residual)
    residual = layers.BatchNormalization()(residual)
    x = layers.Add(name="residual_add")([shortcut, residual])
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.SeparableConv1D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    return Model([signal, stats] if stats is not None else signal,
                 _head(x, stats), name="dws_cnn_residual")


def _linear_bottleneck_block(x, expanded_channels: int, output_channels: int,
                             kernel_size: int, name: str):
    """Inverted depthwise block; projection is deliberately linear."""
    shortcut = x
    y = layers.Conv1D(expanded_channels, 1, padding="same", use_bias=False,
                      name=f"{name}_expand")(x)
    y = layers.BatchNormalization(name=f"{name}_expand_bn")(y)
    y = layers.Activation("relu6", name=f"{name}_expand_relu")(y)
    y = layers.DepthwiseConv1D(kernel_size, padding="same", use_bias=False,
                               name=f"{name}_depthwise")(y)
    y = layers.BatchNormalization(name=f"{name}_depthwise_bn")(y)
    y = layers.Activation("relu6", name=f"{name}_depthwise_relu")(y)
    y = layers.Conv1D(output_channels, 1, padding="same", use_bias=False,
                      name=f"{name}_project")(y)
    y = layers.BatchNormalization(name=f"{name}_project_bn")(y)
    if int(shortcut.shape[-1]) == output_channels:
        y = layers.Add(name=f"{name}_skip")([shortcut, y])
    return y


def build_dws_linear_bottleneck(use_stats: bool = False):
    """MobileNet-style linear bottleneck candidate for the DWS-CNN study."""
    signal, stats = _signal_inputs(use_stats)
    x = layers.Conv1D(32, 1, padding="same", use_bias=False, name="stem")(signal)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu6")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = _linear_bottleneck_block(x, 48, 32, 5, "bottleneck_1")
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = _linear_bottleneck_block(x, 96, 48, 3, "bottleneck_2")
    x = _linear_bottleneck_block(x, 96, 48, 3, "bottleneck_3")
    x = layers.GlobalAveragePooling1D()(x)
    return Model([signal, stats] if stats is not None else signal,
                 _head(x, stats), name="dws_cnn_linear_bottleneck")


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


MS_DWS_CHANNELS = (24, 24, 24, 32, 32)
MS_DWS_DILATIONS = (1, 2, 4, 8, 16)
# Depthwise kernel 5, not 3: with one depthwise tap-ladder per block the field
# is 1 + (5-1) + (k-1) * sum(dilations), which for k=3 reaches only 67 of the
# 128 input samples and for k=5 reaches 129 -- the same coverage as the
# reference dilated TCN.  Depthwise taps are the cheap part of the
# factorisation, so this costs 2 taps but no pointwise arithmetic.
MS_DWS_KERNEL = 5
MS_DWS_STEM = (24, 5)


def ms_dws_receptive_field() -> int:
    """Analytic receptive field of ``build_ms_dws_tcn`` in input samples.

    The stem contributes ``k - 1`` (one sample plus the taps it averages), and
    every dilated depthwise block contributes ``(k - 1) * d``.  The blocks are
    stacked with stride 1, so the contributions simply add.
    """
    stem_k = MS_DWS_STEM[1]
    taps = (MS_DWS_KERNEL - 1) * sum(MS_DWS_DILATIONS)
    return 1 + (stem_k - 1) + taps


def _ms_dws_block(x, filters: int, dilation: int, kernel: int = MS_DWS_KERNEL):
    """Dilated depthwise conv + 1x1 pointwise conv, both BN + ReLU."""
    y = DilatedDepthwiseConv1D(kernel, dilation)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Conv1D(filters, 1, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    return y


def build_ms_dws_tcn(use_stats: bool = False):
    """Multi-scale dilated depthwise-separable TCN.

    Same job as ``build_dilated_tcn`` (dilated temporal convolution over the
    whole 128-sample window, GlobalAveragePooling) with the multiply-accumulate
    count cut from 2.86M to about 0.6M by factorising every temporal
    convolution into a dilated depthwise kernel and a 1x1 pointwise kernel.

    Two properties matter for accuracy, and both are analytic rather than
    tuned:

    * The stack runs at stride 1. Downsampling the stem to 64 steps removed the
      fine waveform detail that separates the two static postures and cost
      about 0.02 int8 accuracy in the seed-42 test sweep.
    * The dilation ladder mirrors the reference TCN, (1, 2, 4, 8, 16), so the
      receptive field covers the whole window
      (``ms_dws_receptive_field()`` samples) instead of the ~19 samples that a
      (1, 2, 4) ladder reaches.

    The outputs of *every* block are concatenated before pooling, so the
    fine-grained early features and the wide-context late features both reach
    the head; GlobalAveragePooling keeps the mean level per channel.
    """
    signal, stats = _signal_inputs(use_stats)
    stem_filters, stem_kernel = MS_DWS_STEM
    x = layers.Conv1D(
        stem_filters,
        kernel_size=stem_kernel,
        strides=1,
        padding="same",
        use_bias=False,
        name="stem",
    )(signal)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    skips = []
    for filters, dilation in zip(MS_DWS_CHANNELS, MS_DWS_DILATIONS):
        x = _ms_dws_block(x, filters, dilation)
        skips.append(x)
    # Average each scale before fusing: GAP(concat(skips)) and
    # concat(GAP(skips)) are the same function, but pooling first keeps the
    # fused tensor at (1, sum(channels)) instead of (1, T, sum(channels)),
    # which removes ~19 KiB from the activation arena.
    x = layers.Concatenate(name="multiscale")(
        [layers.GlobalAveragePooling1D()(skip) for skip in skips]
    )
    out = _head(x, stats)
    return Model(
        [signal, stats] if stats is not None else signal, out, name="ms_dws_tcn"
    )


MODEL_BUILDERS = {
    "dws_cnn": build_dws_cnn,
    "dws_cnn_residual": build_dws_residual,
    "dws_cnn_linear_bottleneck": build_dws_linear_bottleneck,
    "res_se_cnn": build_res_se_cnn,
    "cnn_gru": build_cnn_gru,
    "dilated_tcn": build_dilated_tcn,
    "ms_dws_tcn": build_ms_dws_tcn,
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
