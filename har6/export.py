"""TFLite conversion, evaluation and host latency measurement."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import tensorflow as tf


def convert_float32(inference_model) -> bytes:
    converter = tf.lite.TFLiteConverter.from_keras_model(inference_model)
    return converter.convert()


def convert_int8(
    inference_model,
    X_cal: np.ndarray,
    S_cal: Optional[np.ndarray],
) -> bytes:
    converter = tf.lite.TFLiteConverter.from_keras_model(inference_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_dataset():
        for i in range(len(X_cal)):
            signal = X_cal[i : i + 1].astype(np.float32)
            if S_cal is None:
                yield [signal]
            else:
                yield [signal, S_cal[i : i + 1].astype(np.float32)]

    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def _quantize(array: np.ndarray, detail: dict) -> np.ndarray:
    dtype = detail["dtype"]
    if dtype == np.int8:
        scale, zero_point = detail["quantization"]
        if scale <= 0:
            raise ValueError("int8 input has a non-positive quantization scale")
        return np.clip(np.rint(array / scale + zero_point), -128, 127).astype(np.int8)
    if dtype == np.uint8:
        scale, zero_point = detail["quantization"]
        if scale <= 0:
            raise ValueError("uint8 input has a non-positive quantization scale")
        return np.clip(np.rint(array / scale + zero_point), 0, 255).astype(np.uint8)
    return array.astype(dtype)


def _dequantize(array: np.ndarray, detail: dict) -> np.ndarray:
    if detail["dtype"] in (np.int8, np.uint8):
        scale, zero_point = detail["quantization"]
        return (array.astype(np.float32) - zero_point) * scale
    return array.astype(np.float32)


def _set_inputs(interpreter, details, X, S) -> None:
    for detail in details:
        name = detail["name"].lower()
        is_stats = "stats" in name
        array = S if is_stats else X
        if array is None:
            raise ValueError(f"Model expects input {detail['name']!r} but S is None")
        interpreter.set_tensor(detail["index"], _quantize(array, detail))


def _output(interpreter) -> np.ndarray:
    detail = interpreter.get_output_details()[0]
    return _dequantize(interpreter.get_tensor(detail["index"]), detail)


def predict(
    model_bytes: bytes,
    X: np.ndarray,
    S: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Run a TFLite model on all windows, batching when the graph permits."""
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    details = interpreter.get_input_details()
    n = len(X)

    try:
        for detail in details:
            new_shape = [n, *detail["shape"][1:]]
            interpreter.resize_tensor_input(detail["index"], new_shape, strict=False)
        interpreter.allocate_tensors()
        _set_inputs(interpreter, details, X, S)
        interpreter.invoke()
        return _output(interpreter)
    except Exception:
        # Fixed-batch graph: fall back to one window at a time.
        interpreter = tf.lite.Interpreter(model_content=model_bytes)
        interpreter.allocate_tensors()
        details = interpreter.get_input_details()
        batches = []
        for i in range(n):
            _set_inputs(
                interpreter,
                details,
                X[i : i + 1],
                None if S is None else S[i : i + 1],
            )
            interpreter.invoke()
            batches.append(_output(interpreter)[0])
        return np.asarray(batches, dtype=np.float32)


def measure_latency(
    model_bytes: bytes,
    n_warmup: int = 10,
    n_runs: int = 100,
) -> dict:
    """Measure Invoke() only, batch 1, on the host CPU."""
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    details = interpreter.get_input_details()
    for detail in details:
        shape = detail["shape"]
        zeros = np.zeros(shape, dtype=np.float32)
        interpreter.set_tensor(detail["index"], _quantize(zeros, detail))

    for _ in range(n_warmup):
        interpreter.invoke()

    timings = []
    for _ in range(n_runs):
        start = time.perf_counter()
        interpreter.invoke()
        timings.append((time.perf_counter() - start) * 1000.0)

    arr = np.asarray(timings, dtype=np.float64)
    return {
        "runs": int(n_runs),
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def input_summary(model_bytes: bytes) -> dict:
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    return {
        "inputs": [
            {
                "name": d["name"],
                "shape": [int(v) for v in d["shape"]],
                "dtype": np.dtype(d["dtype"]).name,
                "quantization": [float(d["quantization"][0]), int(d["quantization"][1])],
            }
            for d in interpreter.get_input_details()
        ],
        "outputs": [
            {
                "name": d["name"],
                "shape": [int(v) for v in d["shape"]],
                "dtype": np.dtype(d["dtype"]).name,
                "quantization": [float(d["quantization"][0]), int(d["quantization"][1])],
            }
            for d in interpreter.get_output_details()
        ],
    }
