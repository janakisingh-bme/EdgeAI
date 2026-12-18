"""Flatbuffer, quantization, op-set, arena and dilation verification gates."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from tensorflow.lite.python import schema_py_generated as schema

from . import config, export

OP_NAMES = {
    getattr(schema.BuiltinOperator, name): name
    for name in dir(schema.BuiltinOperator)
    if name.isupper()
}

TYPE_BYTES = {
    schema.TensorType.FLOAT64: 8,
    schema.TensorType.FLOAT32: 4,
    schema.TensorType.FLOAT16: 2,
    schema.TensorType.BFLOAT16: 2,
    schema.TensorType.FLOAT8_E4M3FN: 1,
    schema.TensorType.FLOAT8_E5M2: 1,
    schema.TensorType.INT64: 8,
    schema.TensorType.INT32: 4,
    schema.TensorType.INT16: 2,
    schema.TensorType.INT8: 1,
    schema.TensorType.INT4: 0.5,
    schema.TensorType.INT2: 0.25,
    schema.TensorType.UINT64: 8,
    schema.TensorType.UINT32: 4,
    schema.TensorType.UINT16: 2,
    schema.TensorType.UINT8: 1,
    schema.TensorType.UINT4: 0.5,
    schema.TensorType.BOOL: 1,
    schema.TensorType.COMPLEX64: 8,
    schema.TensorType.COMPLEX128: 16,
    schema.TensorType.STRING: 0,
    schema.TensorType.RESOURCE: 0,
    schema.TensorType.VARIANT: 0,
}


def _shape(tensor) -> list[int]:
    shape = tensor.ShapeAsNumpy()
    if shape is None:
        return []
    return [int(v) for v in shape]


def _shape_product(shape: list[int]) -> int:
    if not shape:
        return 1
    value = 1
    for dim in shape:
        value *= max(1, int(dim))
    return value


def _tensor_bytes(tensor) -> float:
    return _shape_product(_shape(tensor)) * float(
        TYPE_BYTES.get(tensor.Type(), 4)
    )


def _macs_for_op(op, subgraph, model) -> int:
    code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
    try:
        if code == schema.BuiltinOperator.CONV_2D:
            out = _shape(subgraph.Tensors(op.Outputs(0)))
            filt = _shape(subgraph.Tensors(op.Inputs(1)))
            # TFLite filter: [out_channels, k_h, k_w, in_channels]
            if len(out) == 4 and len(filt) == 4:
                return int(out[1] * out[2] * filt[0] * filt[1] * filt[2] * filt[3])
        if code == schema.BuiltinOperator.DEPTHWISE_CONV_2D:
            out = _shape(subgraph.Tensors(op.Outputs(0)))
            filt = _shape(subgraph.Tensors(op.Inputs(1)))
            # TFLite depthwise filter: [1, k_h, k_w, out_channels]
            if len(out) == 4 and len(filt) == 4:
                return int(out[1] * out[2] * filt[3] * filt[1] * filt[2])
        if code == schema.BuiltinOperator.FULLY_CONNECTED:
            filt = _shape(subgraph.Tensors(op.Inputs(1)))
            if len(filt) == 2:
                return int(filt[0] * filt[1])
    except Exception:
        return 0
    return 0


def parse_flatbuffer(model_bytes: bytes) -> dict:
    model = schema.Model.GetRootAsModel(model_bytes, 0)
    subgraph = model.Subgraphs(0)
    ops: list[str] = []
    conv_dilations: list[tuple[int, int]] = []
    depthwise_dilations: list[tuple[int, int]] = []
    tensor_bytes = 0.0
    constant_bytes = 0.0
    activation_bytes = 0.0
    macs = 0

    for i in range(subgraph.TensorsLength()):
        tensor = subgraph.Tensors(i)
        size = _tensor_bytes(tensor)
        tensor_bytes += size
        # Constant tensors reference a buffer that carries data; activations
        # reference an empty buffer, either index 0 or a dedicated empty slot.
        buffer = model.Buffers(tensor.Buffer())
        is_constant = buffer is not None and buffer.DataLength() > 0
        if is_constant:
            constant_bytes += size
        else:
            activation_bytes += size

    for i in range(subgraph.OperatorsLength()):
        op = subgraph.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        ops.append(OP_NAMES.get(code, str(code)))
        macs += _macs_for_op(op, subgraph, model)
        if code == schema.BuiltinOperator.CONV_2D:
            options = op.BuiltinOptions()
            if options is not None:
                conv = schema.Conv2DOptions()
                conv.Init(options.Bytes, options.Pos)
                conv_dilations.append(
                    (int(conv.DilationHFactor()), int(conv.DilationWFactor()))
                )
        elif code == schema.BuiltinOperator.DEPTHWISE_CONV_2D:
            options = op.BuiltinOptions()
            if options is not None:
                dw = schema.DepthwiseConv2DOptions()
                dw.Init(options.Bytes, options.Pos)
                depthwise_dilations.append(
                    (int(dw.DilationHFactor()), int(dw.DilationWFactor()))
                )

    return {
        "ops": sorted(set(ops)),
        "op_sequence": ops,
        "conv_dilations": conv_dilations,
        "depthwise_dilations": depthwise_dilations,
        "tensor_bytes": tensor_bytes,
        "constant_bytes": constant_bytes,
        "activation_bytes": activation_bytes,
        # TFLM may split fused activations and keep a few staging buffers, so
        # the arena is estimated from live (non-constant) tensors plus 10%.
        "arena_estimate_bytes": int(activation_bytes * 1.1) + 4 * 1024,
        "macs": int(macs),
    }


def describe_model(
    model_bytes: bytes,
    model_name: str,
    variant: str = "",
    seed: int | None = None,
    precision: str = "",
) -> dict:
    parsed = parse_flatbuffer(model_bytes)
    summary = export.input_summary(model_bytes)
    return {
        "model": model_name,
        "variant": variant,
        "seed": seed,
        "precision": precision,
        "size_bytes": len(model_bytes),
        "params": None,
        "macs": parsed["macs"],
        "activation_bytes": parsed["activation_bytes"],
        "constant_bytes": parsed["constant_bytes"],
        "arena_estimate_bytes": parsed["arena_estimate_bytes"],
        "ops": parsed["ops"],
        "conv_dilations": parsed["conv_dilations"],
        "depthwise_dilations": parsed["depthwise_dilations"],
        "inputs": summary["inputs"],
        "outputs": summary["outputs"],
    }


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def verify_no_dilation(desc: dict) -> None:
    bad = [pair for pair in desc["conv_dilations"] if pair != (1, 1)]
    _assert(not bad, f"{desc['model']} has unexpected dilation pairs: {bad}")


def verify_tcn(desc: dict) -> None:
    pairs = desc["conv_dilations"]
    heights = {h for h, _ in pairs}
    widths = {w for _, w in pairs}
    _assert(heights == {1}, f"TCN dilation must be on W, got heights {heights}")
    _assert(
        {2, 4, 8, 16}.issubset(widths),
        f"TCN missing time-axis dilations, got widths {widths}",
    )
    expanded = [pair for pair in pairs if pair[1] > 1]
    _assert(
        len(expanded) == 8,
        f"TCN expected 8 expanded convs, got {len(expanded)}: {pairs}",
    )
    _assert(
        "SPACE_TO_BATCH_ND" not in desc["ops"]
        and "BATCH_TO_SPACE_ND" not in desc["ops"],
        "TCN must not use space-to-batch",
    )
    _assert(
        desc["macs"] > 0,
        "TCN MACs were not computed from the flatbuffer",
    )


def verify_ms_dws_tcn(desc: dict) -> None:
    """Multi-scale dilated depthwise-separable TCN gate."""
    dw = desc.get("depthwise_dilations", [])
    _assert(dw, f"{desc['model']} has no DEPTHWISE_CONV_2D ops")
    heights = {h for h, _ in dw}
    widths = {w for _, w in dw}
    _assert(heights == {1}, f"depthwise dilation must be on W, got heights {heights}")
    _assert(
        {2, 4}.issubset(widths),
        f"{desc['model']} missing time-axis depthwise dilations, got widths {widths}",
    )
    # Stem and pointwise convs stay at unit dilation.
    bad = [pair for pair in desc["conv_dilations"] if pair != (1, 1)]
    _assert(not bad, f"{desc['model']} has unexpected CONV_2D dilations: {bad}")
    _assert(
        "DEPTHWISE_CONV_2D" in desc["ops"] and "CONV_2D" in desc["ops"],
        f"{desc['model']} missing depthwise/pointwise conv ops: {desc['ops']}",
    )
    _assert(
        "SPACE_TO_BATCH_ND" not in desc["ops"]
        and "BATCH_TO_SPACE_ND" not in desc["ops"],
        "multi-scale TCN must not use space-to-batch",
    )
    _assert(desc["macs"] > 0, "multi-scale TCN MACs were not computed")


def verify_int8(desc: dict) -> None:
    for item in desc["inputs"]:
        _assert(
            item["dtype"] == "int8",
            f"{desc['model']} int8 model has input dtype {item['dtype']}",
        )
    for item in desc["outputs"]:
        _assert(
            item["dtype"] == "int8",
            f"{desc['model']} int8 model has output dtype {item['dtype']}",
        )


def verify_common(desc: dict) -> None:
    _assert("CUSTOM" not in desc["ops"], f"{desc['model']} contains CUSTOM ops")
    _assert(
        "SPACE_TO_BATCH_ND" not in desc["ops"]
        and "BATCH_TO_SPACE_ND" not in desc["ops"],
        f"{desc['model']} uses space-to-batch",
    )


def verify_model(
    model_bytes: bytes,
    model_name: str,
    precision: str,
    variant: str = "",
    seed: int | None = None,
) -> dict:
    desc = describe_model(
        model_bytes,
        model_name=model_name,
        variant=variant,
        seed=seed,
        precision=precision,
    )
    verify_common(desc)
    if model_name == "dilated_tcn":
        verify_tcn(desc)
    elif model_name == "ms_dws_tcn":
        verify_ms_dws_tcn(desc)
    else:
        verify_no_dilation(desc)
    if precision == "int8":
        verify_int8(desc)
    return desc


def resolver_union(results_dir: Path) -> list[str]:
    ops: set[str] = set()
    for path in results_dir.rglob("*.tflite"):
        desc = describe_model(path.read_bytes(), model_name=path.stem)
        ops.update(desc["ops"])
    return sorted(ops)


def verify_all(results_dir: Path) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    checked: list[str] = []
    for path in sorted(results_dir.rglob("*.tflite")):
        model_name = "unknown"
        for name in config.MODEL_NAMES:
            if name in path.parts:
                model_name = name
                break
        precision = "int8" if "int8" in path.name else "float32"
        try:
            desc = verify_model(
                path.read_bytes(),
                model_name=model_name,
                precision=precision,
            )
            checked.append(str(path))
            print(
                f"OK   {path.relative_to(results_dir)}  "
                f"ops={','.join(desc['ops'])}  "
                f"macs={desc['macs']:,}  "
                f"arena~{desc['arena_estimate_bytes'] / 1024:.0f}KiB"
            )
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures.append(f"{path}: {exc}")
            print(f"FAIL {path.relative_to(results_dir)}: {exc}")
    return checked, failures


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Verify HAR6 TFLite artifacts")
    parser.add_argument(
        "--results",
        type=Path,
        default=config.RESULTS_DIR,
        help="results directory to scan",
    )
    args = parser.parse_args(argv)
    checked, failures = verify_all(args.results)
    if failures:
        print(f"\n{len(failures)} failure(s) across {len(checked)} checked files.")
        return 1
    print(f"\nAll {len(checked)} model(s) passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
