"""Training utilities: deterministic setup, class weights, cosine schedule."""

from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical

from . import config, models


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def class_weight_dict(value: float) -> dict[int, float]:
    return {
        i: float(value) if i in (config.SITTING_INDEX, config.STANDING_INDEX) else 1.0
        for i in range(config.NUM_CLASSES)
    }


def sample_weights(y: np.ndarray, class_weight: dict[int, float]) -> np.ndarray:
    return np.array([class_weight[int(v)] for v in y], dtype=np.float32)


def make_dataset(
    X: np.ndarray,
    S: Optional[np.ndarray],
    y_cat: np.ndarray,
    weights: np.ndarray,
    batch_size: int,
    seed: int,
    shuffle: bool = True,
) -> tf.data.Dataset:
    if S is None:
        ds = tf.data.Dataset.from_tensor_slices((X, y_cat, weights))
    else:
        ds = tf.data.Dataset.from_tensor_slices(((X, S), y_cat, weights))
    if shuffle:
        ds = ds.shuffle(
            buffer_size=len(y_cat), seed=seed, reshuffle_each_iteration=True
        )
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train_one(
    model_name: str,
    use_stats: bool,
    X_train: np.ndarray,
    S_train: Optional[np.ndarray],
    y_train: np.ndarray,
    class_weight: dict[int, float],
    seed: int,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    learning_rate: float = config.LEARNING_RATE,
    verbose: int = 2,
):
    """Build and train one model; returns (model, history, seconds)."""
    set_seed(seed)
    model = models.build_model(model_name, use_stats=use_stats)

    steps_per_epoch = max(1, math.ceil(len(y_train) / batch_size))
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=learning_rate,
        decay_steps=epochs * steps_per_epoch,
        alpha=0.01,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=schedule),
        loss=tf.keras.losses.CategoricalCrossentropy(
            from_logits=True, label_smoothing=config.LABEL_SMOOTHING
        ),
        metrics=["accuracy"],
    )

    y_cat = to_categorical(y_train, num_classes=config.NUM_CLASSES).astype(np.float32)
    weights = sample_weights(y_train, class_weight)
    ds = make_dataset(
        X_train,
        S_train,
        y_cat,
        weights,
        batch_size=batch_size,
        seed=seed,
        shuffle=True,
    )

    started = time.time()
    history = model.fit(ds, epochs=epochs, verbose=verbose)
    elapsed = time.time() - started
    return model, history, elapsed


def make_inference_model(model: Model) -> Model:
    """Append softmax to the logits model for deployment-friendly outputs."""
    probs = layers.Softmax(name="probabilities")(model.output)
    return Model(model.input, probs, name=f"{model.name}_inference")


def apply_bias(model: Model, bias: np.ndarray) -> None:
    """Add a validation-fitted bias to the final logits layer."""
    bias = np.asarray(bias, dtype=np.float32).reshape(config.NUM_CLASSES)
    layer = model.get_layer("logits")
    layer.bias.assign(layer.bias + tf.constant(bias, dtype=tf.float32))


def save_history(history, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(history.history.keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", *keys])
        for epoch in range(len(history.history[keys[0]])):
            writer.writerow([epoch + 1, *[history.history[k][epoch] for k in keys]])
