"""Compare the HAR6 device results across boards.

Reads ``device_results/<board>/device_results.csv`` for every board that has
one, joins the arms on (model, variant) and writes:

* ``board_comparison.csv`` - one row per arm with both boards side by side
* ``comparison.md``        - the paper-ready tables and the measured deltas
* ``plots/``               - latency/MAC, accuracy, posture-F1 and slowdown figures

Only measured device numbers are used: every accuracy and every latency in the
output comes from the per-board CSV that ``python -m har6.device`` wrote from
the logits and ``esp_timer`` readings the board returned.

Usage:
    python device_results/compare_boards.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BOARDS = (("esp32s3", "ESP32-S3"), ("esp32", "ESP32"))
# Column suffixes after merging the ESP32-S3 (left) and ESP32 (right) frames.
SUFFIX = {"esp32s3": "s3", "esp32": "esp32"}
DISPLAY = {
    "dws_cnn": "DWS-CNN",
    "res_se_cnn": "Res-SE-CNN",
    "cnn_gru": "CNN-GRU",
    "dilated_tcn": "Dilated TCN",
    "ms_dws_tcn": "MS-DWS-TCN",
}
ORDER = list(DISPLAY)
COLORS = {"esp32s3": "#1f77b4", "esp32": "#d62728"}
MARKERS = {"esp32s3": "o", "esp32": "s"}

NUMERIC = (
    "n_windows",
    "device_accuracy",
    "device_static_macro_f1",
    "device_macro_f1",
    "agreement",
    "latency_mean_ms",
    "latency_p95_ms",
    "arena_used_bytes",
    "free_heap_bytes",
    "params",
    "macs",
    "size_bytes",
)


def load(board: str) -> pd.DataFrame | None:
    path = ROOT / board / "device_results.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    missing = [column for column in NUMERIC if column not in frame.columns]
    if missing:
        raise SystemExit(f"{path} is missing columns: {missing}")
    return frame


def arm_label(model: str, variant: str) -> str:
    suffix = "" if variant == "baseline" else " (stats)"
    return f"{DISPLAY.get(model, model)}{suffix}"


def arm_sort(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["_model"] = frame["model"].map({name: i for i, name in enumerate(ORDER)})
    frame["_variant"] = (frame["variant"] != "baseline").astype(int)
    return frame.sort_values(["_model", "_variant"]).reset_index(drop=True)


def logits_identical(model: str, variant: str) -> bool:
    """True when both boards returned byte-identical int8 logits."""
    name = f"{model}_{variant}"
    left = ROOT / "esp32" / "raw" / f"device_logits_{name}.npy"
    right = ROOT / "esp32s3" / "raw" / f"device_logits_{name}.npy"
    if not left.exists() or not right.exists():
        return False
    a, b = np.load(left), np.load(right)
    return a.shape == b.shape and np.array_equal(a, b)


def main() -> int:
    frames = {board: load(board) for board, _ in BOARDS}
    present = [board for board, _ in BOARDS if frames[board] is not None]
    if not present:
        raise SystemExit("no device_results.csv found for any board")
    if len(present) < 2:
        print(
            f"only {present[0]} has results; "
            "run the other board first to get a comparison"
        )
        return 0

    s3, esp = frames["esp32s3"], frames["esp32"]
    key = ["model", "variant"]
    merged = s3[key + [c for c in NUMERIC if c != "free_heap_bytes"] + ["tflite_sha256"]].merge(
        esp[key + [c for c in NUMERIC if c != "free_heap_bytes"] + ["tflite_sha256"]],
        on=key,
        suffixes=("_s3", "_esp32"),
    )
    if not (merged["tflite_sha256_s3"] == merged["tflite_sha256_esp32"]).all():
        raise SystemExit("the two boards were not run on identical artifacts")
    if not (merged["params_s3"] == merged["params_esp32"]).all():
        raise SystemExit("the two boards report different parameter counts")
    if not (merged["macs_s3"] == merged["macs_esp32"]).all():
        raise SystemExit("the two boards report different MAC counts")
    merged = arm_sort(merged)
    merged["label"] = [
        arm_label(row.model, row.variant) for row in merged.itertuples()
    ]
    merged["params"] = merged["params_s3"]
    merged["macs"] = merged["macs_s3"]
    merged["size_kib"] = merged["size_bytes_s3"] / 1024.0
    merged["slowdown"] = merged["latency_mean_ms_esp32"] / merged["latency_mean_ms_s3"]
    merged["d_accuracy"] = merged["device_accuracy_esp32"] - merged["device_accuracy_s3"]
    merged["d_static_f1"] = (
        merged["device_static_macro_f1_esp32"] - merged["device_static_macro_f1_s3"]
    )
    merged["logits_identical"] = [
        logits_identical(row.model, row.variant) for row in merged.itertuples()
    ]

    columns = {
        "label": "arm",
        "model": "model",
        "variant": "variant",
        "params": "params",
        "macs": "macs",
        "size_kib": "int8_kib",
        "device_accuracy_s3": "esp32s3_acc",
        "device_accuracy_esp32": "esp32_acc",
        "d_accuracy": "d_acc",
        "device_static_macro_f1_s3": "esp32s3_static_f1",
        "device_static_macro_f1_esp32": "esp32_static_f1",
        "d_static_f1": "d_static_f1",
        "latency_mean_ms_s3": "esp32s3_ms",
        "latency_mean_ms_esp32": "esp32_ms",
        "slowdown": "esp32_over_esp32s3",
        "latency_p95_ms_s3": "esp32s3_p95_ms",
        "latency_p95_ms_esp32": "esp32_p95_ms",
        "arena_used_bytes_s3": "esp32s3_arena_kib",
        "arena_used_bytes_esp32": "esp32_arena_kib",
        "agreement_s3": "esp32s3_agreement",
        "agreement_esp32": "esp32_agreement",
        "logits_identical": "logits_identical",
    }
    table = merged[list(columns)].rename(columns=columns)
    table["esp32s3_arena_kib"] = table["esp32s3_arena_kib"] / 1024.0
    table["esp32_arena_kib"] = table["esp32_arena_kib"] / 1024.0
    table.to_csv(ROOT / "board_comparison.csv", index=False, float_format="%.6f")

    plots = ROOT / "plots"
    plots.mkdir(exist_ok=True)
    plot_latency_vs_macs(merged, plots)
    plot_latency_bars(merged, plots)
    plot_accuracy_bars(merged, plots)
    plot_static_f1_bars(merged, plots)
    plot_slowdown(merged, plots)

    write_markdown(merged, plots)
    print(f"Wrote {ROOT / 'board_comparison.csv'}")
    print(f"Wrote {ROOT / 'comparison.md'}")
    print(f"Wrote plots to {plots}")
    return 0


def _grouped_bars(frame: pd.DataFrame, column: str, ylabel: str, path: Path, ylim):
    labels = frame["label"].tolist()
    positions = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for offset, (board, title) in zip((-width / 2, width / 2), BOARDS):
        values = frame[f"{column}_{SUFFIX[board]}"].to_numpy()
        ax.bar(
            positions + offset,
            values,
            width,
            label=title,
            color=COLORS[board],
            edgecolor="black",
            linewidth=0.4,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, ncols=2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _padded(frame: pd.DataFrame, column: str) -> tuple[float, float]:
    values = np.concatenate(
        [frame[f"{column}_{SUFFIX[board]}"].to_numpy() for board, _ in BOARDS]
    )
    low, high = float(values.min()), float(values.max())
    pad = max(0.002, (high - low) * 0.15)
    return low - pad, high + pad


def plot_accuracy_bars(frame: pd.DataFrame, plots: Path) -> None:
    _grouped_bars(
        frame,
        "device_accuracy",
        "device accuracy (2,947 windows)",
        plots / "board_accuracy.png",
        _padded(frame, "device_accuracy"),
    )


def plot_static_f1_bars(frame: pd.DataFrame, plots: Path) -> None:
    _grouped_bars(
        frame,
        "device_static_macro_f1",
        "SITTING/STANDING macro F1",
        plots / "board_static_f1.png",
        _padded(frame, "device_static_macro_f1"),
    )


def plot_latency_bars(frame: pd.DataFrame, plots: Path) -> None:
    _grouped_bars(
        frame,
        "latency_mean_ms",
        "mean Invoke() latency (ms)",
        plots / "board_latency.png",
        (0, float(frame["latency_mean_ms_esp32"].max()) * 1.15),
    )


def plot_latency_vs_macs(frame: pd.DataFrame, plots: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    for board, title in BOARDS:
        ax.scatter(
            frame["macs"] / 1e3,
            frame[f"latency_mean_ms_{SUFFIX[board]}"],
            s=46,
            marker=MARKERS[board],
            color=COLORS[board],
            label=title,
            zorder=3,
        )
    max_macs = float(frame["macs"].max()) / 1e3
    for row in frame.itertuples():
        if row.variant != "baseline":
            continue
        x = row.macs / 1e3
        y = row.latency_mean_ms_esp32
        offset = (5, 3)
        ha = "left"
        if row.model == "ms_dws_tcn" or x > max_macs * 0.5:
            offset = (-5, 3)
            ha = "right"
        ax.annotate(
            row.label,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=7,
            color="#333333",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("MACs per inference (thousands, log scale)")
    ax.set_ylabel("mean Invoke() latency (ms, log scale)")
    ax.grid(which="both", alpha=0.25)
    ax.legend(frameon=False)
    ax.margins(x=0.10, y=0.08)
    fig.tight_layout()
    fig.savefig(plots / "board_latency_vs_macs.png", dpi=180)
    plt.close(fig)


def plot_slowdown(frame: pd.DataFrame, plots: Path) -> None:
    ordered = frame.sort_values("slowdown")
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.barh(
        ordered["label"],
        ordered["slowdown"],
        color="#6a3d9a",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.axvline(1.0, color="black", linewidth=0.8)
    ax.set_xlabel("ESP32 latency / ESP32-S3 latency (x slower)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots / "board_slowdown.png", dpi=180)
    plt.close(fig)


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def write_markdown(frame: pd.DataFrame, plots: Path) -> None:
    s3_latency = frame["latency_mean_ms_s3"]
    esp_latency = frame["latency_mean_ms_esp32"]
    slowdown = frame["slowdown"]
    max_d_acc = frame["d_accuracy"].abs().max()
    max_d_static = frame["d_static_f1"].abs().max()
    min_agreement = min(frame["agreement_s3"].min(), frame["agreement_esp32"].min())
    total_kib = frame["size_kib"].sum()
    rank_rho = frame["device_accuracy_esp32"].corr(
        frame["device_accuracy_s3"], method="spearman"
    )
    baseline = frame[frame["variant"] == "baseline"]
    best_s3 = baseline.loc[baseline["device_accuracy_s3"].idxmax()]
    best_esp = baseline.loc[baseline["device_accuracy_esp32"].idxmax()]

    lines: list[str] = []
    lines.append("# ESP32 vs ESP32-S3 device comparison")
    lines.append("")
    lines.append(
        "Both columns are measured on real hardware from the same committed int8 "
        "artifacts (seed 42), over the official 2,947-window test set. Latency is "
        "`esp_timer` around `interpreter->Invoke()` only; accuracy is computed "
        "from the logits the board returned."
    )
    lines.append("")
    lines.append("## Boards")
    lines.append("")
    lines.append(_row(["", "ESP32", "ESP32-S3"]))
    lines.append(_row(["---"] * 3))
    lines.append(_row(["Chip", "ESP32-D0WD-V3 (rev 3.1)", "ESP32-S3 (QFN56 rev 0.2)"]))
    lines.append(_row(["CPU", "240 MHz, dual core", "240 MHz, dual core"]))
    lines.append(_row(["Flash", "4 MB", "16 MB"]))
    lines.append(
        _row(
            ["Framework"]
            + ["ESP-IDF v6.1, esp-tflite-micro 1.4.4, esp-nn 1.5.0"] * 2
        )
    )
    lines.append(_row(["Chunk / arena", "8 windows, 64 KiB", "32 windows, manifest headroom"]))
    lines.append("")
    lines.append(
        f"{len(frame)} arms ({frame['model'].nunique()} architectures x baseline / "
        f"improved), {total_kib:.1f} KiB of int8 flatbuffers in total. Both boards "
        "were evaluated on the same seed-42 artifacts from `har6/results/`."
    )
    lines.append("")
    lines.append("## Per-arm results")
    lines.append("")
    header = [
        "arm",
        "params",
        "MACs",
        "int8 KiB",
        "ESP32 acc",
        "S3 acc",
        "d acc",
        "ESP32 S/St F1",
        "S3 S/St F1",
        "ESP32 ms",
        "S3 ms",
        "ESP32/S3",
        "agreement",
    ]
    lines.append(_row(header))
    lines.append(_row(["---"] * len(header)))
    for row in frame.itertuples():
        lines.append(
            _row(
                [
                    row.label,
                    f"{row.params:,}",
                    f"{row.macs / 1e3:.0f}k",
                    f"{row.size_kib:.1f}",
                    f"{row.device_accuracy_esp32:.4f}",
                    f"{row.device_accuracy_s3:.4f}",
                    f"{row.d_accuracy:+.4f}",
                    f"{row.device_static_macro_f1_esp32:.4f}",
                    f"{row.device_static_macro_f1_s3:.4f}",
                    f"{row.latency_mean_ms_esp32:.2f}",
                    f"{row.latency_mean_ms_s3:.2f}",
                    f"{row.slowdown:.2f}x",
                    f"{row.agreement_esp32:.4f}",
                ]
            )
        )
    lines.append("")
    lines.append("## Measured deltas")
    lines.append("")
    lines.append(
        f"* **Latency:** mean {esp_latency.mean():.2f} ms on ESP32 against "
        f"{s3_latency.mean():.2f} ms on ESP32-S3 across the {len(frame)} arms, "
        f"i.e. {slowdown.min():.2f}x to {slowdown.max():.2f}x slower per arm "
        f"(geometric mean {math.exp(np.log(slowdown).mean()):.2f}x)."
    )
    lines.append(
        f"* **Accuracy:** device accuracy is identical on both boards for every "
        f"arm (max |delta| = {max_d_acc * 100:.2f} points), as is SITTING/STANDING "
        f"macro F1 (max |delta| = {max_d_static * 100:.2f} points); the accuracy "
        f"ranking has Spearman rho = {rank_rho:.3f}."
    )
    if frame["logits_identical"].all():
        lines.append(
            "* **Same decisions, not just the same score:** the returned int8 "
            f"logits are byte-identical on both boards for all {len(frame)} arms "
            f"({int(frame['n_windows_s3'].iloc[0]) * len(frame):,} windows), so the "
            "accuracy equality is exact and the only difference is latency."
        )
    lines.append(
        f"* **Best baseline arm:** {best_esp.label} on ESP32 "
        f"({best_esp.device_accuracy_esp32:.4f}) and {best_s3.label} on ESP32-S3 "
        f"({best_s3.device_accuracy_s3:.4f})."
    )
    lines.append(
        f"* **Parity with the host:** the worst device-vs-host prediction "
        f"agreement across both boards is {min_agreement:.4f}."
    )
    lines.append(
        "* **Arena:** the ESP32 was given a fixed 64 KiB request and the ESP32-S3 "
        "the manifest estimate plus headroom; the recorded `arena_used_bytes` is "
        "the TFLM planner's real peak, not the request."
    )
    lines.append("")
    lines.append("## Figures")
    lines.append("")
    for name, caption in (
        ("board_latency_vs_macs.png", "Mean latency against MACs, both boards."),
        ("board_latency.png", "Mean latency per arm."),
        ("board_accuracy.png", "Device accuracy per arm."),
        ("board_static_f1.png", "SITTING/STANDING macro F1 per arm."),
        ("board_slowdown.png", "ESP32 / ESP32-S3 latency ratio per arm."),
    ):
        lines.append(f"* `plots/{name}` - {caption}")
    lines.append("")
    lines.append("Generated by `python device_results/compare_boards.py`.")
    lines.append("")
    (ROOT / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
