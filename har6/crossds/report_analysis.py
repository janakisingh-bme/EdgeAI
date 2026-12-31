"""Derived report tables, post-hoc Wilcoxon tests and figure.

Reads only saved RealWorld evaluation outputs; performs no inference, training,
preprocessing, scaler fitting or model changes.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "har6" / "results" / "crossds" / "realworld" / "evaluation"
POSTHOC = ROOT / "har6" / "results" / "crossds" / "realworld" / "posthoc"
REPORT_DIR = ROOT / "har6" / "results" / "crossds" / "report"

POSITIONS = ["waist", "thigh"]
DATASETS = ["6class", "5class_no_lying"]
FAMILIES = ["raw_baseline", "gravity"]
METRICS = {"accuracy": "accuracy", "macro_f1": "macro_f1"}


def _wilcoxon_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-subject family means and paired two-sided Wilcoxon tests."""
    per_seed = pd.read_csv(EVAL / "per_subject_per_seed.csv")
    rows = []
    summary_rows = []

    for position in POSITIONS:
        for dataset in DATASETS:
            for metric in METRICS:
                sub = per_seed[
                    (per_seed["position"] == position)
                    & (per_seed["dataset"] == dataset)
                ]
                # Average each subject over seeds, architectures and precisions.
                subject_family = (
                    sub.groupby(["subject", "family"])[metric]
                    .mean()
                    .unstack("family")
                )
                raw = subject_family["raw_baseline"].to_numpy(float)
                gravity = subject_family["gravity"].to_numpy(float)
                diff = raw - gravity

                w = stats.wilcoxon(
                    raw,
                    gravity,
                    zero_method="wilcox",
                    alternative="two-sided",
                    method="auto",
                )
                ranks = stats.rankdata(np.abs(diff))
                w_pos = float(ranks[diff > 0].sum())
                w_neg = float(ranks[diff < 0].sum())
                rank_biserial = (
                    (w_pos - w_neg) / (w_pos + w_neg)
                    if (w_pos + w_neg) > 0
                    else float("nan")
                )
                summary_rows.append(
                    {
                        "position": position,
                        "dataset": dataset,
                        "metric": metric,
                        "n_subjects": int(len(raw)),
                        "raw_mean": float(raw.mean()),
                        "raw_median": float(np.median(raw)),
                        "gravity_mean": float(gravity.mean()),
                        "gravity_median": float(np.median(gravity)),
                        "mean_diff_raw_minus_gravity": float(diff.mean()),
                        "median_diff_raw_minus_gravity": float(
                            np.median(diff)
                        ),
                        "n_raw_gt_gravity": int((diff > 0).sum()),
                        "n_raw_lt_gravity": int((diff < 0).sum()),
                        "n_ties": int((diff == 0).sum()),
                        "wilcoxon_stat": float(w.statistic),
                        "p_value_two_sided": float(w.pvalue),
                        "rank_biserial": float(rank_biserial),
                    }
                )
                for subject in subject_family.index:
                    rows.append(
                        {
                            "position": position,
                            "dataset": dataset,
                            "metric": metric,
                            "subject": int(subject),
                            "raw_baseline_mean": float(
                                subject_family.loc[subject, "raw_baseline"]
                            ),
                            "gravity_mean": float(
                                subject_family.loc[subject, "gravity"]
                            ),
                            "diff_raw_minus_gravity": float(
                                subject_family.loc[subject, "raw_baseline"]
                                - subject_family.loc[subject, "gravity"]
                            ),
                        }
                    )

    per_subject = pd.DataFrame(rows)
    summary = pd.DataFrame(summary_rows)
    per_subject.to_csv(
        POSTHOC / "per_subject_raw_vs_gravity.csv", index=False
    )
    summary.to_csv(POSTHOC / "wilcoxon_summary.csv", index=False)
    meta = {
        "status": "post-hoc analysis after RealWorld predictions were seen",
        "input": "har6/results/crossds/realworld/evaluation/per_subject_per_seed.csv",
        "test": "paired two-sided Wilcoxon signed-rank test (scipy.stats.wilcoxon)",
        "scipy_version": scipy.__version__,
        "zero_method": "wilcox",
        "alternative": "two-sided",
        "method": "auto",
        "unit": "subject (n=15)",
        "per_subject_aggregation": (
            "For each subject, accuracy or macro-F1 was averaged across seeds "
            "42-46, five architectures and both precisions within each family "
            "(10 model/precision seed-mean cells). The paired test compares the "
            "resulting raw_baseline and gravity subject means."
        ),
        "metrics": ["accuracy", "macro_f1"],
        "datasets": DATASETS,
        "positions": POSITIONS,
    }
    (POSTHOC / "wilcoxon_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return per_subject, summary


def _family_table() -> pd.DataFrame:
    """RealWorld family-level table: mean across 10 model/precision cells."""
    metrics = pd.read_csv(EVAL / "metrics_summary.csv")
    rows = []
    for position in POSITIONS:
        for dataset in DATASETS:
            for family in FAMILIES:
                sub = metrics[
                    (metrics["position"] == position)
                    & (metrics["dataset"] == dataset)
                    & (metrics["family"] == family)
                ]
                assert len(sub) == 10, (position, dataset, family, len(sub))
                row = {
                    "position": position,
                    "dataset": dataset,
                    "family": family,
                    "n_cells": int(len(sub)),
                    "n_architectures": int(sub["model"].nunique()),
                    "n_precisions": int(sub["precision"].nunique()),
                }
                for col in ["accuracy_mean", "macro_f1_mean"]:
                    name = col.replace("_mean", "")
                    vals = sub[col].to_numpy(float)
                    row[f"{name}_mean"] = float(vals.mean())
                    row[f"{name}_sd_across_cells"] = float(
                        vals.std(ddof=1)
                    )
                    row[f"{name}_min_cell"] = float(vals.min())
                    row[f"{name}_max_cell"] = float(vals.max())
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(REPORT_DIR / "realworld_family_table.csv", index=False)
    return table


def _static_to_laying() -> pd.DataFrame:
    """Waist gravity sitting/standing -> LAYING rates from mean CMs."""
    cms = json.loads(
        (EVAL / "confusion_matrices_mean.json").read_text(encoding="utf-8")
    )
    rows = []
    for model in ["dws_cnn", "res_se_cnn", "cnn_gru", "dilated_tcn", "ms_dws_tcn"]:
        for precision in ["float32", "int8"]:
            key = f"6class/waist/gravity/{model}/{precision}"
            arr = np.asarray(cms[key], dtype=float)
            rows.append(
                {
                    "position": "waist",
                    "family": "gravity",
                    "dataset": "6class",
                    "model": model,
                    "precision": precision,
                    "n_windows_sitting": float(arr[3].sum()),
                    "n_windows_standing": float(arr[4].sum()),
                    "sitting_to_laying_rate": float(arr[3, 5] / arr[3].sum()),
                    "standing_to_laying_rate": float(arr[4, 5] / arr[4].sum()),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(POSTHOC / "waist_gravity_static_to_laying.csv", index=False)

    agg_rows = []
    for precision in ["float32", "int8", "both"]:
        sub = df if precision == "both" else df[df["precision"] == precision]
        agg_rows.append(
            {
                "precision": precision,
                "n_model_cells": int(len(sub)),
                "sitting_to_laying_rate_mean": float(
                    sub["sitting_to_laying_rate"].mean()
                ),
                "sitting_to_laying_rate_sd": float(
                    sub["sitting_to_laying_rate"].std(ddof=1)
                ),
                "standing_to_laying_rate_mean": float(
                    sub["standing_to_laying_rate"].mean()
                ),
                "standing_to_laying_rate_sd": float(
                    sub["standing_to_laying_rate"].std(ddof=1)
                ),
            }
        )
    pd.DataFrame(agg_rows).to_csv(
        POSTHOC / "waist_gravity_static_to_laying_summary.csv", index=False
    )
    return df


def _figure(table: pd.DataFrame) -> None:
    """One 2x2 figure: accuracy and macro-F1 for 6-class and 5-class."""
    order = [
        ("waist", "raw_baseline", "waist raw"),
        ("waist", "gravity", "waist gravity"),
        ("thigh", "raw_baseline", "thigh raw"),
        ("thigh", "gravity", "thigh gravity"),
    ]
    colors = ["#2b6cb0", "#dd6b20", "#63b3ed", "#f6ad55"]
    panels = [
        ("6class", "accuracy", "6-class accuracy"),
        ("6class", "macro_f1", "6-class macro-F1"),
        ("5class_no_lying", "accuracy", "5-class (no lying) accuracy"),
        ("5class_no_lying", "macro_f1", "5-class (no lying) macro-F1"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    x = np.arange(len(order))
    for ax, (dataset, metric, title) in zip(axes.ravel(), panels):
        means, sds = [], []
        for position, family, _ in order:
            r = table[
                (table["position"] == position)
                & (table["dataset"] == dataset)
                & (table["family"] == family)
            ].iloc[0]
            means.append(r[f"{metric}_mean"])
            sds.append(r[f"{metric}_sd_across_cells"])
        bars = ax.bar(
            x,
            means,
            yerr=sds,
            capsize=3,
            color=colors,
            edgecolor="black",
            linewidth=0.6,
        )
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, _, label in order], rotation=15)
        ax.set_ylim(0, 0.72)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        if metric == "accuracy":
            ax.set_ylabel("score")
        for bar, mean in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                mean + 0.012,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.suptitle(
        "RealWorld 2016 zero-shot: family means over 10 model/precision cells "
        "(error bars: SD across cells; seeds 42-46)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = REPORT_DIR / "realworld_raw_vs_gravity.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> int:
    POSTHOC.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    _, summary = _wilcoxon_tables()
    table = _family_table()
    _static_to_laying()
    _figure(table)
    print(summary.to_string(index=False))
    print()
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
