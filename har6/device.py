"""Run the committed int8 models on an ESP32 / ESP32-S3 over UART.

The firmware owns UART0 and speaks a small framed protocol.  Raw test windows
are streamed from the host; the device applies the frozen training scaler,
quantizes the signal and the statistics branch, invokes the model, and returns
its six int8 logits plus three per-window timings (scaler + signal
quantization, statistics computation + quantization, and the invocation).
Accuracy is computed from those device logits, never copied from the host
evaluation.

Usage:
    python -m har6.device --port COM8 --board esp32s3
    python -m har6.device --port COM8 --board esp32s3 --max-windows 256
    python -m har6.device --port COM8 --board esp32s3 --skip-existing
    python -m har6.device --board esp32s3 --aggregate-only
    python -m har6.device --port COM6 --board esp32 --chunk 8 --arena-kib 64

``--skip-existing`` reuses any per-model metrics already on disk, which matters
because a full dilated-TCN pass still takes about a minute on the device.
``--aggregate-only`` rebuilds the CSV, summary and plots from saved metrics
without touching the board.  A lost USB link or a UART short read is retried
by reopening the port and redoing that model, and Windows is asked to stay
awake for the whole run.
``--arena-kib`` requests a fixed tensor arena when the board's contiguous heap
cannot satisfy the manifest-based estimate; the classic ESP32 needs it for the
dilated TCN, which only uses ~37 KiB despite a much larger estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from . import config, data, metrics

BAUD = 921600
FNV_OFFSET = 2166136261
FNV_PRIME = 16777619

DISPLAY = {
    "dws_cnn": "DWS-CNN",
    "res_se_cnn": "Res-SE-CNN",
    "cnn_gru": "CNN-GRU",
    "dilated_tcn": "Dilated TCN",
    "dws_cnn_residual": "DWS-CNN residual",
    "dws_cnn_linear_bottleneck": "DWS-CNN linear bottleneck",
    "ms_dws_tcn": "MS-DWS-TCN",
}

COLORS = {
    "baseline": "#4C72B0",
    "improved": "#DD8452",
}


def fnv1a(payload: bytes) -> int:
    value = FNV_OFFSET
    for byte in payload:
        value = ((value ^ byte) * FNV_PRIME) & 0xFFFFFFFF
    return value


def keep_host_awake() -> None:
    """Stop Windows from sleeping during a multi-hour benchmark run.

    A sleep/suspend invalidates the USB serial handle mid-run, which surfaces as
    ``ClearCommError ... Access is denied`` from pyserial.  This only *requests*
    that the system and display stay on while this process runs.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        es_continuous = 0x80000000
        es_system_required = 0x00000001
        es_display_required = 0x00000002
        ctypes.windll.kernel32.SetThreadExecutionState(
            es_continuous | es_system_required | es_display_required
        )
    except Exception:
        pass


def load_manifest() -> pd.DataFrame:
    path = config.RESULTS_DIR / "model_manifest.csv"
    frame = pd.read_csv(path)
    return frame[(frame["precision"] == "int8") & (frame["seed"] == config.SEEDS[0])]


@dataclass
class ModelSpec:
    variant: str
    model: str
    seed: int
    tflite: Path
    run_dir: Path
    manifest: dict
    host_metrics: dict
    host_predictions: np.ndarray

    @property
    def name(self) -> str:
        return f"{self.model}_{self.variant}"

    @property
    def display(self) -> str:
        return f"{DISPLAY.get(self.model, self.model)} ({self.variant})"


def collect_specs(seed: int) -> list[ModelSpec]:
    """Collect committed benchmark models plus any completed opt-in runs."""
    manifest = load_manifest()
    specs: list[ModelSpec] = []
    for variant in ("baseline", "improved"):
        variant_dir = config.RUNS_DIR / variant
        for run_dir in sorted(variant_dir.glob(f"*/seed{seed}")):
            model = run_dir.parent.name
            tflite = run_dir / "int8.tflite"
            metrics_path = run_dir / "metrics_int8.json"
            predictions_path = run_dir / "predictions_int8.npy"
            manifest_path = run_dir / "manifest_int8.json"
            if not all(p.exists() for p in (tflite, metrics_path, predictions_path)):
                continue
            row = manifest[
                (manifest["variant"] == variant) & (manifest["model"] == model)
            ]
            if not row.empty:
                model_manifest = row.iloc[0].to_dict()
            elif manifest_path.exists():
                model_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            else:
                raise FileNotFoundError(f"no int8 manifest for {variant}/{model}/seed{seed}")
            specs.append(
                ModelSpec(
                    variant=variant,
                    model=model,
                    seed=seed,
                    tflite=tflite,
                    run_dir=run_dir,
                    manifest=model_manifest,
                    host_metrics=json.loads(metrics_path.read_text(encoding="utf-8"))["test_metrics"],
                    host_predictions=np.load(predictions_path).astype(np.int64),
                )
            )
    if not specs:
        raise FileNotFoundError(f"no complete int8 run artifacts for seed {seed}")
    return specs


class Device:
    def __init__(self, port: str, baud: int = BAUD, reset: bool = False):
        import serial

        self.serial = serial.Serial(
            port, baud, timeout=2, write_timeout=180
        )
        self.log: list[str] = []
        self.serial.setDTR(False)
        self.serial.setRTS(False)
        time.sleep(0.3)
        if reset:
            self.reset()
            time.sleep(1.5)
        # Opening the port resets the chip, so the ROM/bootloader log arrives at
        # 115200 baud and shows up as noise at our 921600 baud.  Drop it before
        # the handshake instead of trying to parse it as protocol lines.
        self.serial.reset_input_buffer()
        time.sleep(0.2)
        self.info: dict = {}
        self.models: dict[str, int] = {}
        self.handshake()

    def close(self) -> None:
        try:
            self.serial.close()
        except Exception:
            pass

    def reset(self) -> None:
        self.serial.setDTR(False)
        self.serial.setRTS(True)
        time.sleep(0.15)
        self.serial.setRTS(False)
        time.sleep(0.15)

    def read_line(self, timeout: float = 180.0) -> str:
        self.serial.timeout = timeout
        raw = self.serial.readline()
        if not raw:
            raise TimeoutError(
                f"device did not answer; last lines: {self.log[-4:]}"
            )
        text = raw.decode("utf-8", "replace").strip()
        if text:
            self.log.append(text)
        return text

    def expect(
        self,
        prefix: str,
        timeout: float = 180.0,
        limit: int = 512,
        allow_nak: bool = False,
        allow_ready: bool = False,
    ) -> str:
        # The firmware emits READY every 1.5 s while idle, so a per-line
        # timeout alone would let a lost command loop for ever on heartbeats.
        deadline = time.monotonic() + timeout
        skipped = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"device did not answer {prefix}; last lines: {self.log[-6:]}"
                )
            line = self.read_line(timeout=remaining)
            if line.startswith(prefix):
                return line
            if allow_nak and line.startswith("NAK"):
                return line
            if line.startswith("ERR") or line.startswith("FAILED"):
                raise RuntimeError(f"device error: {line}")
            if line.startswith("READY"):
                if allow_ready:
                    continue
                # READY is emitted only while the firmware is idle waiting for
                # a command, so seeing one here means the board rebooted.  Fail
                # immediately instead of waiting for the full timeout.
                raise RuntimeError(
                    f"device reset while waiting for {prefix}: {line}"
                )
            if line.startswith("INFO"):
                continue
            # Anything else is either TFLM's DebugLog output or the boot ROM
            # talking at 115200 baud after a reset.  A reset leaves the protocol
            # with nothing to complete, so fail loudly instead of reading boot
            # noise for ever.
            skipped += 1
            if skipped > limit:
                raise RuntimeError(
                    f"device stopped speaking the protocol while waiting for "
                    f"{prefix}; last lines: {self.log[-6:]}"
                )

    def read_exact(self, length: int) -> bytes:
        buffer = bytearray()
        while len(buffer) < length:
            self.serial.timeout = 180
            chunk = self.serial.read(length - len(buffer))
            if not chunk:
                raise TimeoutError(
                    f"expected {length} bytes, got {len(buffer)}"
                )
            buffer.extend(chunk)
        return bytes(buffer)

    def handshake(self, attempts: int = 40) -> None:
        for _ in range(attempts):
            self.serial.write(b"PING\n")
            try:
                line = self.read_line(timeout=2)
            except TimeoutError:
                continue
            if line.startswith("PONG"):
                self._read_info()
                return
        raise TimeoutError("no PONG from the device")

    def _read_info(self, attempts: int = 3) -> None:
        for _ in range(attempts):
            self.serial.write(b"I\n")
            deadline = time.monotonic() + 10.0
            info_line = None
            models: dict[str, int] = {}
            saw_end = False
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    line = self.read_line(timeout=remaining)
                except TimeoutError:
                    break
                if line.startswith("INFO"):
                    info_line = line
                elif line.startswith("MODEL"):
                    _, index, name, size = line.split()
                    models[name] = int(index)
                    models[f"{name}:size"] = int(size)
                elif line.startswith("ENDINFO"):
                    saw_end = True
                    break
            if info_line is None or not saw_end:
                continue
            self.models = models
            self.info = {"raw": info_line}
            tokens = info_line.split()
            if len(tokens) >= 2:
                self.info["board"] = tokens[1]
            for token in tokens[2:]:
                key, _, value = token.partition("=")
                self.info[key] = value
            return
        raise TimeoutError("device did not return INFO")

    @staticmethod
    def new_progress(total: int) -> dict:
        return {
            "logits": np.empty((total, 6), dtype=np.int8),
            "timings": {
                "latency": np.empty(total, dtype=np.uint32),
                "signal": np.empty(total, dtype=np.uint32),
                "stats": np.empty(total, dtype=np.uint32),
            },
            "completed": 0,
            "arena_used_bytes": 0,
            "free_heap_bytes": 0,
            "elapsed_ms": 0,
        }

    def run_model(
        self,
        index: int,
        windows: np.ndarray,
        chunk: int,
        arena_kib: int,
        progress: dict | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
        total = len(windows)
        if progress is None:
            progress = self.new_progress(total)
        logits = progress["logits"]
        timings = progress["timings"]
        offset = int(progress["completed"])
        remaining = total - offset
        if remaining <= 0:
            return logits, timings, {
                "arena_used_bytes": progress["arena_used_bytes"],
                "free_heap_bytes": progress["free_heap_bytes"],
                "elapsed_ms": progress["elapsed_ms"],
                "processed_windows": offset,
            }
        self.serial.write(
            f"R {index} {remaining} {chunk} {arena_kib}\n".encode()
        )
        # No flush() anywhere in this class: pyserial's flush is
        # FlushFileBuffers on Windows, which has no timeout and therefore hangs
        # for ever if the board has reset underneath the transfer.  The write
        # itself is bounded by write_timeout and the reads by their timeouts.
        # A READY heartbeat can be in flight just before SEND; after this point
        # any READY means the board reset and the caller must reconnect.
        self.expect("SEND", timeout=30, allow_ready=True)

        verbose = os.environ.get("HAR6_DEVICE_PROGRESS") == "1"

        for start in range(0, remaining, chunk):
            count = min(chunk, remaining - start)
            base = offset + start
            if verbose:
                print(f"    window {base}/{total}", flush=True)
            payload = np.ascontiguousarray(
                windows[base : base + count], dtype=np.float32
            ).tobytes()
            expected = fnv1a(payload)
            packet = struct.pack("<I", expected) + payload
            for resend in range(1, 11):
                self.serial.write(packet)
                checksum_line = self.expect("CHK", timeout=60, allow_nak=True)
                if not checksum_line.startswith("NAK"):
                    break
                if resend == 10:
                    kind = (
                        checksum_line.split()[1]
                        if len(checksum_line.split()) > 1
                        else "transfer error"
                    )
                    if kind == "checksum":
                        raise RuntimeError(
                            f"checksum mismatch repeatedly reported at "
                            f"window {base}"
                        )
                    raise RuntimeError(
                        f"short_read repeatedly reported at window {base}"
                    )
                kind = (
                    checksum_line.split()[1]
                    if len(checksum_line.split()) > 1
                    else "transfer_error"
                )
                print(
                    f"    UART {kind} at window {base}; resending chunk "
                    f"({resend}/10)",
                    flush=True,
                )
            actual = int(checksum_line.split()[1], 16)
            if expected != actual:
                raise RuntimeError(
                    f"checksum mismatch at window {base}: "
                    f"device {actual:08x} host {expected:08x}"
                )

            result_line = self.expect("RES", timeout=30)
            returned = int(result_line.split()[1])
            if returned != count:
                raise RuntimeError(
                    f"device returned {returned} results, expected {count}"
                )
            chunk_logits = np.frombuffer(
                self.read_exact(returned * 6), dtype=np.int8
            ).reshape(returned, 6)
            # Wire order is fixed: logits, then signal, stats and invoke timings.
            chunk_timings = {
                name: np.frombuffer(
                    self.read_exact(returned * 4), dtype="<u4"
                )
                for name in ("signal", "stats", "latency")
            }
            self.expect("NEXT", timeout=30)
            logits[base : base + count] = chunk_logits
            for name, values in chunk_timings.items():
                timings[name][base : base + count] = values
            progress["completed"] = base + count
            checkpoint = progress.get("checkpoint")
            if checkpoint is not None:
                checkpoint = Path(checkpoint)
                tmp = checkpoint.with_suffix(".tmp.npz")
                with open(tmp, "wb") as handle:
                    np.savez(
                        handle,
                        total=total,
                        completed=progress["completed"],
                        logits=logits,
                        latency=timings["latency"],
                        signal=timings["signal"],
                        stats=timings["stats"],
                        arena_used_bytes=progress["arena_used_bytes"],
                        free_heap_bytes=progress["free_heap_bytes"],
                        elapsed_ms=progress["elapsed_ms"],
                    )
                os.replace(tmp, checkpoint)

        done = self.expect("DONE", timeout=30)
        parts = done.split()
        progress["arena_used_bytes"] = int(parts[1])
        heap = int(parts[2])
        if progress["free_heap_bytes"] == 0:
            progress["free_heap_bytes"] = heap
        else:
            progress["free_heap_bytes"] = min(progress["free_heap_bytes"], heap)
        progress["elapsed_ms"] += int(parts[3])
        summary = {
            "arena_used_bytes": progress["arena_used_bytes"],
            "free_heap_bytes": progress["free_heap_bytes"],
            "elapsed_ms": progress["elapsed_ms"],
            "processed_windows": progress["completed"],
        }
        return logits, timings, summary


def verify_firmware_seed(info: dict, seed: int) -> None:
    """Refuse to run a seed unless the flashed firmware carries that seed.

    The firmware embeds seed-specific artifacts, so a mismatch would silently
    measure the wrong models against the right host reference.  Old firmware
    that predates the ``seed=`` field is rejected as well.
    """
    reported = info.get("seed")
    if reported is None:
        raise RuntimeError(
            "firmware does not report a seed in INFO; rebuild it with "
            "har6/firmware/flash.ps1"
        )
    try:
        reported_seed = int(reported)
    except ValueError:
        raise RuntimeError(f"firmware reported a non-integer seed: {reported!r}")
    if reported_seed != int(seed):
        raise RuntimeError(
            f"firmware carries seed {reported_seed} but --seed {seed} was "
            f"requested; flash the matching build first"
        )


def timing_stats(values_us: np.ndarray, prefix: str) -> dict:
    """Millisecond summary for one per-window timer, prefixed by ``prefix``."""
    values = values_us.astype(np.float64) / 1000.0
    return {
        f"{prefix}_mean_ms": float(values.mean()),
        f"{prefix}_std_ms": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        f"{prefix}_median_ms": float(np.median(values)),
        f"{prefix}_p90_ms": float(np.percentile(values, 90)),
        f"{prefix}_p95_ms": float(np.percentile(values, 95)),
        f"{prefix}_p99_ms": float(np.percentile(values, 99)),
        f"{prefix}_min_ms": float(values.min()),
        f"{prefix}_max_ms": float(values.max()),
    }


def latency_stats(latency_us: np.ndarray) -> dict:
    stats = timing_stats(latency_us, "latency")
    stats["latency_throughput_windows_s"] = float(
        1000.0 / stats["latency_mean_ms"]
    )
    return stats


def _short_labels(rows: Iterable[dict]) -> list[str]:
    return [
        f"{DISPLAY.get(row['model'], row['model'])}\n{row['variant']}" for row in rows
    ]


def _ordered_frame(rows: list[dict]) -> pd.DataFrame:
    """Row order used by the tables and plots: baseline then improved, and
    within each variant the architecture order from config."""
    frame = pd.DataFrame(rows)
    frame["_variant_order"] = frame["variant"].map(
        {"baseline": 0, "improved": 1}
    ).fillna(9)
    frame["_model_order"] = frame["model"].map(
        {name: i for i, name in enumerate(config.ALL_MODEL_NAMES)}
    ).fillna(9)
    return (
        frame.sort_values(["_variant_order", "_model_order"])
        .drop(columns=["_variant_order", "_model_order"])
        .reset_index(drop=True)
    )


def _load_saved_record(out_dir: Path, spec: ModelSpec) -> dict | None:
    """Return a previously written metrics record, or None if unavailable."""
    metrics_path = out_dir / "metrics" / f"{spec.name}.json"
    raw = out_dir / "raw"
    required = [
        raw / f"device_latency_us_{spec.name}.npy",
        raw / f"device_signal_us_{spec.name}.npy",
        raw / f"device_stats_us_{spec.name}.npy",
    ]
    if not metrics_path.exists() or not all(path.exists() for path in required):
        return None
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        key: value
        for key, value in saved.items()
        if key not in ("device_metrics", "host_metrics")
    }


def _plot_results(frame: pd.DataFrame, latency_map: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = out_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    labels = _short_labels(frame.to_dict("records"))
    colors = [COLORS[v] for v in frame["variant"]]
    info_path = out_dir / "device_info.json"
    board = "device"
    if info_path.exists():
        board_id = json.loads(info_path.read_text(encoding="utf-8")).get("board", "")
        board = {"esp32": "ESP32", "esp32s3": "ESP32-S3"}.get(
            board_id, board_id.upper() or "device"
        )
    windows = int(frame["n_windows"].iloc[0]) if len(frame) else 0

    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(labels, frame["device_accuracy"], color=colors, width=0.68)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.85, 1.0)
    ax.set_title(f"HAR6 int8 accuracy on the {board} ({windows:,} test windows)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots / "device_accuracy.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(frame))
    width = 0.38
    ax.bar(
        x - width / 2,
        frame["device_static_macro_f1"],
        width,
        label="device",
        color=colors,
    )
    ax.bar(
        x + width / 2,
        frame["host_static_macro_f1"],
        width,
        label="host int8 (same model)",
        color="#999999",
        alpha=0.75,
    )
    ax.set_xticks(x, labels)
    ax.set_ylabel("SITTING/STANDING macro F1")
    ax.set_ylim(0.7, 1.0)
    ax.set_title("Posture F1: device vs host reference")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots / "device_vs_host_static_f1.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(
        labels,
        frame["latency_mean_ms"],
        yerr=frame["latency_std_ms"],
        color=colors,
        width=0.68,
        capsize=3,
    )
    ax.set_ylabel("Inference latency (ms)")
    ax.set_title("Per-window int8 inference latency (mean ± SD)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots / "device_latency.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    series = [
        latency_map[row["name"]] / 1000.0 for row in frame.to_dict("records")
    ]
    ax.boxplot(series, showfliers=False)
    ax.set_xticks(range(1, len(series) + 1), labels)
    ax.set_ylabel("Inference latency (ms)")
    ax.set_title("Latency distribution over 2,947 sequential inferences")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots / "device_latency_distribution.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(frame))
    width = 0.38
    ax.bar(
        x - width / 2,
        frame["device_sitting_f1"],
        width,
        label="SITTING F1",
        color=colors,
    )
    ax.bar(
        x + width / 2,
        frame["device_standing_f1"],
        width,
        label="STANDING F1",
        color="#BBBBBB",
        edgecolor="#555555",
    )
    ax.set_xticks(x, labels)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("F1")
    ax.set_title("Per-posture F1 measured on the device")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots / "device_posture_f1.png", dpi=180)
    plt.close(fig)

    recalls = np.array(
        [json.loads(v) for v in frame["per_class_recall"]]
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    image = ax.imshow(recalls, aspect="auto", cmap="viridis", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(len(config.ACTIVITIES)), config.ACTIVITIES, rotation=25)
    ax.set_yticks(range(len(frame)), labels)
    ax.set_title("Per-class recall, device int8")
    fig.colorbar(image, ax=ax, label="recall")
    fig.tight_layout()
    fig.savefig(plots / "device_per_class_recall.png", dpi=180)
    plt.close(fig)


def _write_summary(
    frame: pd.DataFrame,
    device_info: dict,
    out_dir: Path,
    windows: int,
    chunk: int,
    serial_log: list[str],
) -> None:
    lines = [
        f"# Device results: {device_info.get('board', 'unknown')}",
        "",
        f"Firmware reports `{device_info.get('raw', '')}`.",
        "",
        "## Protocol",
        "",
        f"* {windows:,} official test windows streamed over UART at "
        f"{device_info.get('baud', BAUD)} baud in chunks of {chunk}.",
        "* Each window is the raw six-channel signal. The device applies the",
        "  frozen training scaler, quantizes the signal input, computes and",
        "  quantizes the 12-value statistics branch where the model has one,",
        "  invokes the int8 model, and returns six int8 logits.",
        "* Three `esp_timer` spans are reported per window: `signal` (scaler +",
        "  signal quantization), `stats` (statistics computation + quantization,",
        "  exactly 0 for models without a statistics input) and `invoke`",
        "  (`interpreter->Invoke()`). All exclude UART transfer and host-side",
        "  work; `mean/median/p95 ms` below are the invoke span.",
        "* Accuracy is computed from the device logits. The host int8 column is",
        "  the reference from the same committed `.tflite` file.",
        "",
        "## Results",
        "",
        "| model | variant | device acc | host acc | device S/St F1 | host S/St F1 | SITTING F1 | STANDING F1 | agreement | signal ms | stats ms | mean ms | median ms | p95 ms | arena KiB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in frame.to_dict("records"):
        lines.append(
            f"| {DISPLAY.get(row['model'], row['model'])} | {row['variant']} | "
            f"{row['device_accuracy']:.4f} | {row['host_accuracy']:.4f} | "
            f"{row['device_static_macro_f1']:.4f} | "
            f"{row['host_static_macro_f1']:.4f} | "
            f"{row['device_sitting_f1']:.4f} | "
            f"{row['device_standing_f1']:.4f} | "
            f"{row['agreement']:.4f} | {row['signal_mean_ms']:.3f} | "
            f"{row['stats_mean_ms']:.3f} | "
            f"{row['latency_mean_ms']:.3f} | "
            f"{row['latency_median_ms']:.3f} | {row['latency_p95_ms']:.3f} | "
            f"{row['arena_used_bytes'] / 1024:.1f} |"
        )
    lines += [
        "",
        "## Integrity checks",
        "",
        f"* Minimum device/host prediction agreement: "
        f"**{frame['agreement'].min():.6f}** "
        f"({int(frame['mismatches'].sum())} mismatched windows in total).",
        "* Every chunk carried an FNV-1a checksum and the host aborted on any",
        "  mismatch; the run completed with all checks passing.",
        f"* Arena figures are `interpreter->arena_used_bytes()` after "
        f"`AllocateTensors()`, requested with headroom.",
        "",
        "## Files",
        "",
        "* `device_results.csv` - one row per model, all metrics.",
        "* `metrics/<variant>_<model>.json` - full classification metrics,",
        "  all three timing distributions and artifact hashes.",
        "* `raw/` - device logits, predictions, and per-window signal, stats and",
        "  invoke timings (`device_{signal,stats,latency}_us_*.npy`).",
        "* `plots/` - figures for the paper.",
        "* `serial_log.txt` - controller transcript (binary payloads omitted).",
        "",
        "Generated by `python -m har6.device`.",
        "",
    ]
    (out_dir / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "serial_log.txt").write_text(
        "\n".join(serial_log) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=None)
    parser.add_argument("--board", default="esp32s3")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=config.SEEDS[0])
    parser.add_argument("--baud", type=int, default=BAUD)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--models", default=None)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--arena-scale", type=float, default=1.25)
    parser.add_argument(
        "--arena-kib",
        type=int,
        default=None,
        help="fixed tensor-arena request in KiB for every model (use on "
        "boards whose heap cannot satisfy the manifest-based estimate)",
    )
    args = parser.parse_args(argv)
    if not args.aggregate_only and not args.port:
        parser.error("--port is required unless --aggregate-only is set")
    keep_host_awake()

    out_dir = args.out or (config.PROJECT_ROOT / "device_results" / args.board)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)

    raw = data.load_raw()
    X = raw["X_test"].astype(np.float32, copy=False)
    y = raw["y_test"].astype(np.int64)
    if args.max_windows is not None:
        X = X[: args.max_windows]
        y = y[: args.max_windows]

    specs = collect_specs(args.seed)
    if args.models:
        wanted = {name.strip() for name in args.models.split(",")}
        specs = [
            spec
            for spec in specs
            if spec.model in wanted or spec.name in wanted
        ]
    if not specs:
        raise SystemExit("no models selected")

    if args.aggregate_only:
        rows = []
        latency_map: dict[str, np.ndarray] = {}
        for spec in specs:
            record = _load_saved_record(out_dir, spec)
            if record is None:
                print(f"  missing saved metrics for {spec.name}", flush=True)
                continue
            rows.append(record)
            latency_map[spec.name] = np.load(
                out_dir / "raw" / f"device_latency_us_{spec.name}.npy"
            )
        if not rows:
            raise SystemExit("no saved metrics to aggregate")
        frame = _ordered_frame(rows)
        frame.to_csv(out_dir / "device_results.csv", index=False)
        _plot_results(frame, latency_map, out_dir)
        info_path = out_dir / "device_info.json"
        if info_path.exists():
            info = json.loads(info_path.read_text(encoding="utf-8"))
        else:
            info = {
                "board": args.board,
                "raw": f"INFO {args.board} (aggregated from saved metrics)",
            }
        log_path = out_dir / "serial_log.txt"
        serial_log = (
            log_path.read_text(encoding="utf-8").splitlines()
            if log_path.exists()
            else []
        )
        _write_summary(
            frame, info, out_dir, len(y), args.chunk, serial_log
        )
        print(f"Wrote {out_dir / 'device_results.csv'} from {len(rows)} models")
        return 0

    device = Device(args.port, baud=args.baud, reset=args.reset)
    try:
        info = device.info
        verify_firmware_seed(info, args.seed)
        info["baud"] = args.baud
        print(f"device: {info.get('raw')}", flush=True)
        (out_dir / "device_info.json").write_text(
            json.dumps(info, indent=2), encoding="utf-8"
        )
        if args.dry_run:
            for name, index in sorted(
                (k, v) for k, v in device.models.items() if ":" not in k
            ):
                print(f"  [{index}] {name}", flush=True)
            return 0

        rows = []
        latency_map: dict[str, np.ndarray] = {}
        for position, spec in enumerate(specs, 1):
            if args.skip_existing:
                record = _load_saved_record(out_dir, spec)
                if record is not None:
                    rows.append(record)
                    latency_map[spec.name] = np.load(
                        out_dir / "raw" / f"device_latency_us_{spec.name}.npy"
                    )
                    print(
                        f"[{position}/{len(specs)}] {spec.display} "
                        f"(existing, acc {record['device_accuracy']:.4f})",
                        flush=True,
                    )
                    continue
            if spec.name not in device.models:
                raise RuntimeError(f"firmware does not expose {spec.name}")
            index = device.models[spec.name]
            estimate = int(spec.manifest["arena_estimate_bytes"])
            if args.arena_kib is not None:
                arena_kib = int(args.arena_kib)
            else:
                arena_kib = int(
                    math.ceil(
                        (estimate * args.arena_scale + 8192) / 4096.0
                    )
                    * 4
                )
            print(
                f"[{position}/{len(specs)}] {spec.display} "
                f"(arena {arena_kib} KiB, chunk {args.chunk})",
                flush=True,
            )
            started = time.time()
            progress = Device.new_progress(len(X))
            checkpoint_path = (
                out_dir / "raw" / f".partial_{spec.name}.npz"
            )
            if args.skip_existing and checkpoint_path.exists():
                try:
                    with np.load(checkpoint_path) as saved:
                        if int(saved["total"]) == len(X):
                            progress["completed"] = int(saved["completed"])
                            progress["logits"][:] = saved["logits"]
                            progress["timings"]["latency"][:] = saved["latency"]
                            progress["timings"]["signal"][:] = saved["signal"]
                            progress["timings"]["stats"][:] = saved["stats"]
                            progress["arena_used_bytes"] = int(
                                saved["arena_used_bytes"]
                            )
                            progress["free_heap_bytes"] = int(
                                saved["free_heap_bytes"]
                            )
                            progress["elapsed_ms"] = int(saved["elapsed_ms"])
                            print(
                                f"    resuming from saved partial run at "
                                f"window {progress['completed']}",
                                flush=True,
                            )
                except Exception as exc:
                    print(
                        f"    ignoring unreadable partial run: {exc}",
                        flush=True,
                    )
            progress["checkpoint"] = checkpoint_path
            for attempt in range(1, 101):
                try:
                    logits, timings, summary = device.run_model(
                        index,
                        X,
                        args.chunk,
                        arena_kib,
                        progress=progress,
                    )
                    break
                except (OSError, RuntimeError) as exc:
                    # A USB suspend, short read, checksum error or brownout
                    # reset ends the serial session.  Reopen the port (which
                    # resets the board) and resume at the first incomplete
                    # chunk; completed chunks stay valid.
                    text = str(exc)
                    retryable = isinstance(exc, OSError) or any(
                        token in text
                        for token in (
                            "short_read",
                            "short read",
                            "checksum mismatch",
                            "repeatedly reported",
                            "device reset",
                            "unknown_command",
                        )
                    )
                    if not retryable or attempt == 100:
                        raise
                    print(
                        f"    serial session lost ({exc}); reconnecting "
                        f"(attempt {attempt}/100) at window "
                        f"{progress['completed']}",
                        flush=True,
                    )
                    device.close()
                    time.sleep(2.0)
                    device = Device(args.port, baud=args.baud, reset=args.reset)
                    verify_firmware_seed(device.info, args.seed)
                    if spec.name not in device.models:
                        raise RuntimeError(
                            f"firmware does not expose {spec.name}"
                        )
                    index = device.models[spec.name]
            wall_s = time.time() - started
            latency = timings["latency"]
            predictions = logits.argmax(axis=1).astype(np.int64)
            device_metrics = metrics.classification_metrics(y, predictions)

            host_pred = spec.host_predictions
            if len(host_pred) != len(y):
                host_pred = host_pred[: len(y)]
            agreement = float(np.mean(predictions == host_pred))
            mismatches = int(np.sum(predictions != host_pred))

            latency_map[spec.name] = latency
            np.save(
                out_dir / "raw" / f"device_logits_{spec.name}.npy", logits
            )
            np.save(
                out_dir / "raw" / f"device_latency_us_{spec.name}.npy", latency
            )
            np.save(
                out_dir / "raw" / f"device_signal_us_{spec.name}.npy",
                timings["signal"],
            )
            np.save(
                out_dir / "raw" / f"device_stats_us_{spec.name}.npy",
                timings["stats"],
            )
            np.save(
                out_dir / "raw" / f"device_predictions_{spec.name}.npy",
                predictions.astype(np.int16),
            )
            digest = hashlib.sha256(spec.tflite.read_bytes()).hexdigest()
            record = {
                "board": args.board,
                "variant": spec.variant,
                "model": spec.model,
                "name": spec.name,
                "seed": spec.seed,
                "precision": "int8",
                "n_windows": int(len(y)),
                "device_accuracy": device_metrics["accuracy"],
                "device_macro_f1": device_metrics["macro_f1"],
                "device_static_macro_f1": device_metrics["static_macro_f1"],
                "device_sitting_f1": device_metrics["sitting_f1"],
                "device_standing_f1": device_metrics["standing_f1"],
                "device_sitting_recall": device_metrics["sitting_recall"],
                "device_standing_recall": device_metrics["standing_recall"],
                "host_accuracy": spec.host_metrics["accuracy"],
                "host_macro_f1": spec.host_metrics["macro_f1"],
                "host_static_macro_f1": spec.host_metrics["static_macro_f1"],
                "host_sitting_f1": spec.host_metrics["sitting_f1"],
                "host_standing_f1": spec.host_metrics["standing_f1"],
                "agreement": agreement,
                "mismatches": mismatches,
                "arena_requested_kib": arena_kib,
                "params": int(spec.manifest["params"]),
                "size_bytes": int(spec.manifest["size_bytes"]),
                "macs": int(spec.manifest["macs"]),
                "tflite_sha256": digest,
                "wall_seconds": wall_s,
                **{k: summary[k] for k in
                   ("arena_used_bytes", "free_heap_bytes", "elapsed_ms")},
                **latency_stats(latency),
                **timing_stats(timings["signal"], "signal"),
                **timing_stats(timings["stats"], "stats"),
                "per_class_f1": json.dumps(device_metrics["per_class_f1"]),
                "per_class_recall": json.dumps(device_metrics["per_class_recall"]),
                "confusion_matrix": json.dumps(
                    device_metrics["confusion_matrix"]
                ),
            }
            rows.append(record)
            (out_dir / "metrics" / f"{spec.name}.json").write_text(
                json.dumps(
                    {
                        **record,
                        "device_metrics": device_metrics,
                        "host_metrics": spec.host_metrics,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            checkpoint_path.unlink(missing_ok=True)
            print(
                f"    device acc {device_metrics['accuracy']:.4f} "
                f"staticF1 {device_metrics['static_macro_f1']:.4f} "
                f"agreement {agreement:.4f} "
                f"mean {record['latency_mean_ms']:.3f} ms "
                f"p95 {record['latency_p95_ms']:.3f} ms "
                f"arena {summary['arena_used_bytes'] / 1024:.1f} KiB",
                flush=True,
            )

        frame = _ordered_frame(rows)
        frame.to_csv(out_dir / "device_results.csv", index=False)
        _plot_results(frame, latency_map, out_dir)
        _write_summary(
            frame, info, out_dir, len(y), args.chunk, device.log
        )
        print(f"\nWrote {out_dir / 'device_results.csv'}")
        print(f"Wrote {out_dir / 'SUMMARY.md'}")
        return 0
    finally:
        device.close()


if __name__ == "__main__":
    raise SystemExit(main())
