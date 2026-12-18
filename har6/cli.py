"""Command line interface for the HAR6 benchmark.

Examples
--------
python -m har6.cli smoke --epochs 3
python -m har6.cli sweep --epochs 30
python -m har6.cli run --seeds 42-46 --epochs 30
python -m har6.cli aggregate
python -m har6.cli verify
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, data, export, metrics, models, train, utils, verify


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ensure_results() -> None:
    for path in (
        config.RESULTS_DIR,
        config.SMOKE_DIR,
        config.SWEEP_DIR,
        config.RUNS_DIR,
        config.PLOTS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def _run_dir(root: Path, variant: str, model_name: str, seed: int) -> Path:
    return root / variant / model_name / f"seed{seed}"


def _save_history(history, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    train.save_history(history, run_dir / "history.csv")


def _eval_blob(
    blob: bytes,
    X: np.ndarray,
    S: np.ndarray | None,
    y: np.ndarray,
    model_name: str,
    precision: str,
    variant: str,
    seed: int,
    params: int,
    train_seconds: float,
    class_weight: float,
    bias: np.ndarray,
    latency_runs: int,
) -> tuple[dict, np.ndarray]:
    desc = verify.verify_model(
        blob,
        model_name=model_name,
        precision=precision,
        variant=variant,
        seed=seed,
    )
    desc["params"] = int(params)
    probs = export.predict(blob, X, S)
    preds = probs.argmax(axis=1).astype(np.int16)
    result = metrics.classification_metrics(y, preds)
    latency = export.measure_latency(blob, n_warmup=10, n_runs=latency_runs)
    record = {
        "model": model_name,
        "variant": variant,
        "seed": int(seed),
        "precision": precision,
        "class_weight": float(class_weight),
        "bias": np.asarray(bias, dtype=np.float32).tolist(),
        "train_seconds": float(train_seconds),
        "test_metrics": result,
        "host_latency_ms": latency,
        "manifest": desc,
    }
    return record, preds


def cmd_smoke(args: argparse.Namespace) -> int:
    _ensure_results()
    print("Preparing validation split for smoke test ...")
    split = data.prepare(use_validation=True, seed=args.seed)
    assert split.X_val is not None and split.y_val is not None
    data.save_manifest(split, True, config.SMOKE_DIR / "split_manifest.json")
    utils.write_json(
        config.SMOKE_DIR / "calibration_indices.json",
        {"indices": split.calibration_indices.tolist()},
    )

    rows = []
    for variant in config.VARIANTS:
        use_stats = variant == "improved"
        weight = 1.0 if variant == "baseline" else config.DEFAULT_CLASS_WEIGHT
        cw = train.class_weight_dict(weight)
        S_train_arg = split.S_train if use_stats else None
        S_val_arg = split.S_val if use_stats else None
        for model_name in config.MODEL_NAMES:
            run_dir = _run_dir(config.SMOKE_DIR, variant, model_name, args.seed)
            print(f"\n=== smoke {variant}/{model_name} seed={args.seed} ===")
            model, history, seconds = train.train_one(
                model_name,
                use_stats,
                split.X_train,
                S_train_arg,
                split.y_train,
                cw,
                seed=args.seed,
                epochs=args.epochs,
                verbose=2,
            )
            _save_history(history, run_dir)
            inference = train.make_inference_model(model)
            f32 = export.convert_float32(inference)
            cal = split.calibration_indices
            i8 = export.convert_int8(
                inference,
                split.X_train[cal],
                split.S_train[cal] if use_stats else None,
            )
            bias = np.zeros(config.NUM_CLASSES, dtype=np.float32)
            for precision, blob in (("float32", f32), ("int8", i8)):
                record, preds = _eval_blob(
                    blob,
                    split.X_val,
                    S_val_arg,
                    split.y_val,
                    model_name,
                    precision,
                    variant,
                    args.seed,
                    int(model.count_params()),
                    seconds,
                    weight,
                    bias,
                    latency_runs=20,
                )
                (run_dir / f"{precision}.tflite").write_bytes(blob)
                np.save(run_dir / f"predictions_{precision}.npy", preds)
                utils.write_json(run_dir / f"metrics_{precision}.json", record)
                utils.write_json(run_dir / f"manifest_{precision}.json", record["manifest"])
                m = record["test_metrics"]
                rows.append(
                    {
                        "variant": variant,
                        "model": model_name,
                        "precision": precision,
                        "accuracy": m["accuracy"],
                        "macro_f1": m["macro_f1"],
                        "static_macro_f1": m["static_macro_f1"],
                        "sitting_f1": m["sitting_f1"],
                        "standing_f1": m["standing_f1"],
                        "train_seconds": seconds,
                        "params": int(model.count_params()),
                    }
                )
                print(
                    f"  {precision:7s} acc={m['accuracy']:.4f} "
                    f"macroF1={m['macro_f1']:.4f} staticF1={m['static_macro_f1']:.4f} "
                    f"S_F1={m['sitting_f1']:.4f} St_F1={m['standing_f1']:.4f} "
                    f"{len(blob)/1024:.1f} KiB"
                )
            del model

    with (config.SMOKE_DIR / "smoke_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSmoke summary (validation split):")
    for row in rows:
        print(
            f"  {row['variant']:8s} {row['model']:12s} {row['precision']:7s} "
            f"acc={row['accuracy']:.4f} macroF1={row['macro_f1']:.4f} "
            f"staticF1={row['static_macro_f1']:.4f}"
        )
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    _ensure_results()
    print("Preparing validation split for class-weight sweep ...")
    split = data.prepare(use_validation=True, seed=args.seed)
    assert split.X_val is not None and split.y_val is not None
    data.save_manifest(split, True, config.SWEEP_DIR / "split_manifest.json")
    logits_dir = config.SWEEP_DIR / "logits"
    logits_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_name in config.MODEL_NAMES:
        for weight in config.CLASS_WEIGHT_CANDIDATES:
            print(
                f"\n=== sweep {model_name} weight={weight:.2f} "
                f"epochs={args.epochs} ==="
            )
            cw = train.class_weight_dict(weight)
            model, history, seconds = train.train_one(
                model_name,
                True,
                split.X_train,
                split.S_train,
                split.y_train,
                cw,
                seed=args.seed,
                epochs=args.epochs,
                verbose=2,
            )
            logits = model.predict([split.X_val, split.S_val], verbose=0)
            np.save(logits_dir / f"{model_name}_{weight:.1f}.npy", logits)
            preds = logits.argmax(axis=1)
            m = metrics.classification_metrics(split.y_val, preds)
            row = {
                "model": model_name,
                "weight": float(weight),
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "static_macro_f1": m["static_macro_f1"],
                "sitting_f1": m["sitting_f1"],
                "standing_f1": m["standing_f1"],
                "sitting_recall": m["sitting_recall"],
                "standing_recall": m["standing_recall"],
                "train_seconds": seconds,
            }
            rows.append(row)
            utils.write_json(
                config.SWEEP_DIR / f"{model_name}_{weight:.1f}_metrics.json", row
            )
            _save_history(history, config.SWEEP_DIR / "histories" / model_name / f"w{weight:.1f}")
            print(
                f"  val acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
                f"staticF1={m['static_macro_f1']:.4f} "
                f"S_F1={m['sitting_f1']:.4f} St_F1={m['standing_f1']:.4f}"
            )
            del model

    with (config.SWEEP_DIR / "sweep.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate by weight across the architectures.
    weights = sorted({row["weight"] for row in rows})
    agg = {}
    for weight in weights:
        subset = [row for row in rows if row["weight"] == weight]
        agg[weight] = {
            "accuracy": float(np.mean([r["accuracy"] for r in subset])),
            "macro_f1": float(np.mean([r["macro_f1"] for r in subset])),
            "static_macro_f1": float(
                np.mean([r["static_macro_f1"] for r in subset])
            ),
            "sitting_f1": float(np.mean([r["sitting_f1"] for r in subset])),
            "standing_f1": float(np.mean([r["standing_f1"] for r in subset])),
        }

    baseline_acc = agg[1.0]["accuracy"]
    eligible = [
        w for w in weights if agg[w]["accuracy"] >= baseline_acc - 0.005
    ]
    selected = max(
        eligible,
        key=lambda w: agg[w]["static_macro_f1"] + 0.25 * agg[w]["macro_f1"],
    )

    bias, bias_details = _fit_biases(
        logits_dir,
        y_val=split.y_val,
        groups=split.subj_val,
        weight=selected,
    )

    utils.write_json(
        config.SWEEP_DIR / "selected_weight.json",
        {
            "selected_weight": float(selected),
            "selection_seed": int(args.seed),
            "rule": (
                "maximize mean validation static macro-F1 + 0.25*mean macro-F1 "
                "subject to mean accuracy >= weight=1.0 mean accuracy - 0.005"
            ),
            "per_weight": {f"{w:.1f}": agg[w] for w in weights},
        },
    )
    utils.write_json(config.SWEEP_DIR / "bias.json", bias)
    utils.write_json(config.SWEEP_DIR / "bias_details.json", bias_details)

    print(
        f"\nSelected SITTING/STANDING weight: {selected:.2f} "
        f"(validation static macro-F1 {agg[selected]['static_macro_f1']:.4f})"
    )
    _print_bias_details(bias_details)
    return 0


def _fit_biases(
    logits_dir: Path, y_val: np.ndarray, groups: np.ndarray, weight: float
):
    """Fit the SITTING/STANDING logit bias per architecture, with LOSO gating."""
    bias = {}
    bias_details = {}
    for model_name in config.MODEL_NAMES:
        logits_path = logits_dir / f"{model_name}_{weight:.1f}.npy"
        if not logits_path.exists():
            # A model added after the last sweep has no validation logits; keep
            # its bias at zero rather than failing the refit.
            bias[model_name] = [0.0] * config.NUM_CLASSES
            continue
        logits = np.load(logits_path)
        fitted, cv = metrics.fit_bias_cv(
            logits, y_val, groups, classes=config.BIAS_CLASSES
        )
        bias[model_name] = fitted.tolist()
        before = metrics.classification_metrics(y_val, logits.argmax(axis=1))
        after = metrics.classification_metrics(
            y_val, (logits + fitted).argmax(axis=1)
        )
        bias_details[model_name] = {
            "bias": fitted.tolist(),
            "bias_classes": list(config.BIAS_CLASSES),
            "before_static_macro_f1": before["static_macro_f1"],
            "after_static_macro_f1": after["static_macro_f1"],
            "before_accuracy": before["accuracy"],
            "after_accuracy": after["accuracy"],
            "before_sitting_f1": before["sitting_f1"],
            "after_sitting_f1": after["sitting_f1"],
            "before_standing_f1": before["standing_f1"],
            "after_standing_f1": after["standing_f1"],
            "cross_validation": cv,
        }
    return bias, bias_details


def _print_bias_details(bias_details: dict) -> None:
    for model_name, detail in bias_details.items():
        print(
            f"  bias {model_name:12s} "
            f"S {detail['before_sitting_f1']:.4f}->{detail['after_sitting_f1']:.4f} "
            f"St {detail['before_standing_f1']:.4f}->{detail['after_standing_f1']:.4f} "
            f"staticF1 {detail['before_static_macro_f1']:.4f}->"
            f"{detail['after_static_macro_f1']:.4f} "
            f"acc {detail['before_accuracy']:.4f}->{detail['after_accuracy']:.4f}"
        )


def cmd_refit_bias(args: argparse.Namespace) -> int:
    """Re-fit the posture bias from saved validation logits (no retraining)."""
    split = data.prepare(use_validation=True, seed=args.seed)
    assert split.y_val is not None and split.subj_val is not None
    selected_info = utils.read_json(
        config.SWEEP_DIR / "selected_weight.json",
        {"selected_weight": config.DEFAULT_CLASS_WEIGHT},
    )
    weight = float(selected_info.get("selected_weight", config.DEFAULT_CLASS_WEIGHT))
    logits_dir = config.SWEEP_DIR / "logits"
    bias, bias_details = _fit_biases(
        logits_dir, split.y_val, split.subj_val, weight
    )
    utils.write_json(config.SWEEP_DIR / "bias.json", bias)
    utils.write_json(config.SWEEP_DIR / "bias_details.json", bias_details)
    print(
        f"Re-fitted bias for weight {weight:.2f}, classes "
        f"{list(config.BIAS_CLASSES)}, leave-one-subject-out gating:"
    )
    for model_name, detail in bias_details.items():
        cv = detail["cross_validation"]
        print(
            f"  {model_name:12s} accepted={cv['accepted']!s:5s} "
            f"mean holdout gain {cv['mean_holdout_gain']:+.4f} "
            f"worst {cv['worst_holdout_gain']:+.4f} "
            f"bias {[round(v, 1) for v in detail['bias']]}"
        )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    _ensure_results()
    seeds = utils.parse_seeds(args.seeds)
    variants = utils.parse_names(args.variants, config.VARIANTS)
    model_names = utils.parse_names(args.models, config.ALL_MODEL_NAMES)

    print("Preparing final training split (all 21 official train subjects) ...")
    split = data.prepare(use_validation=False)
    data.save_manifest(split, False, config.RESULTS_DIR / "split_manifest.json")
    utils.write_json(
        config.RESULTS_DIR / "calibration_indices.json",
        {"indices": split.calibration_indices.tolist()},
    )
    utils.write_json(config.RESULTS_DIR / "scalers.json", split.scaler_dict())

    selected_info = utils.read_json(
        config.SWEEP_DIR / "selected_weight.json",
        {"selected_weight": config.DEFAULT_CLASS_WEIGHT},
    )
    selected_weight = float(
        selected_info.get("selected_weight", config.DEFAULT_CLASS_WEIGHT)
    )
    bias_data = utils.read_json(config.SWEEP_DIR / "bias.json", {})
    print(f"Using SITTING/STANDING weight {selected_weight:.2f} for improved runs.")

    total = len(seeds) * len(variants) * len(model_names)
    index = 0
    for variant in variants:
        use_stats = variant == "improved"
        weight = 1.0 if variant == "baseline" else selected_weight
        cw = train.class_weight_dict(weight)
        S_train_arg = split.S_train if use_stats else None
        S_test_arg = split.S_test if use_stats else None
        for model_name in model_names:
            bias = np.asarray(
                bias_data.get(model_name, [0.0] * config.NUM_CLASSES),
                dtype=np.float32,
            )
            for seed in seeds:
                index += 1
                run_dir = _run_dir(config.RUNS_DIR, variant, model_name, seed)
                done_path = run_dir / "done.json"
                if done_path.exists() and not args.force:
                    print(
                        f"[{index}/{total}] skip {variant}/{model_name}/seed{seed}"
                    )
                    continue
                run_dir.mkdir(parents=True, exist_ok=True)
                utils.write_json(
                    run_dir / "started.json",
                    {
                        "started_at": _now(),
                        "variant": variant,
                        "model": model_name,
                        "seed": seed,
                        "class_weight": weight,
                        "epochs": args.epochs,
                    },
                )
                print(
                    f"\n[{index}/{total}] {variant}/{model_name}/seed{seed} "
                    f"(weight={weight:.2f}, epochs={args.epochs})"
                )
                model, history, seconds = train.train_one(
                    model_name,
                    use_stats,
                    split.X_train,
                    S_train_arg,
                    split.y_train,
                    cw,
                    seed=seed,
                    epochs=args.epochs,
                    verbose=2,
                )
                _save_history(history, run_dir)
                if variant == "improved":
                    train.apply_bias(model, bias)
                inference = train.make_inference_model(model)
                f32 = export.convert_float32(inference)
                cal = split.calibration_indices
                i8 = export.convert_int8(
                    inference,
                    split.X_train[cal],
                    split.S_train[cal] if use_stats else None,
                )
                for precision, blob in (("float32", f32), ("int8", i8)):
                    record, preds = _eval_blob(
                        blob,
                        split.X_test,
                        S_test_arg,
                        split.y_test,
                        model_name,
                        precision,
                        variant,
                        seed,
                        int(model.count_params()),
                        seconds,
                        weight,
                        bias if variant == "improved" else np.zeros(6),
                        latency_runs=100,
                    )
                    (run_dir / f"{precision}.tflite").write_bytes(blob)
                    np.save(run_dir / f"predictions_{precision}.npy", preds)
                    utils.write_json(run_dir / f"metrics_{precision}.json", record)
                    utils.write_json(
                        run_dir / f"manifest_{precision}.json", record["manifest"]
                    )
                    m = record["test_metrics"]
                    print(
                        f"  {precision:7s} acc={m['accuracy']:.4f} "
                        f"macroF1={m['macro_f1']:.4f} "
                        f"staticF1={m['static_macro_f1']:.4f} "
                        f"S_F1={m['sitting_f1']:.4f} St_F1={m['standing_f1']:.4f} "
                        f"lat={record['host_latency_ms']['mean_ms']:.2f} ms "
                        f"{len(blob)/1024:.1f} KiB"
                    )
                utils.write_json(
                    run_dir / "done.json",
                    {
                        "completed_at": _now(),
                        "variant": variant,
                        "model": model_name,
                        "seed": seed,
                        "class_weight": weight,
                        "epochs": args.epochs,
                        "train_seconds": seconds,
                        "bias": bias.tolist() if variant == "improved" else [0.0] * 6,
                        "params": int(model.count_params()),
                    },
                )
                del model

    print("\nAll requested runs are complete. Building aggregate tables ...")
    return cmd_aggregate(argparse.Namespace())


def _load_run_records() -> list[dict]:
    records = []
    for path in sorted(config.RUNS_DIR.rglob("metrics_*.json")):
        record = utils.read_json(path)
        if record:
            records.append(record)
    return records


def _metric_row(record: dict) -> dict:
    m = record["test_metrics"]
    manifest = record.get("manifest", {})
    return {
        "variant": record["variant"],
        "model": record["model"],
        "seed": record["seed"],
        "precision": record["precision"],
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "static_macro_f1": m["static_macro_f1"],
        "sitting_precision": m["sitting_precision"],
        "sitting_recall": m["sitting_recall"],
        "sitting_f1": m["sitting_f1"],
        "standing_precision": m["standing_precision"],
        "standing_recall": m["standing_recall"],
        "standing_f1": m["standing_f1"],
        "sitting_to_standing": m["sitting_to_standing"],
        "standing_to_sitting": m["standing_to_sitting"],
        "params": record.get("manifest", {}).get("params"),
        "size_kib": manifest.get("size_bytes", 0) / 1024.0,
        "macs": manifest.get("macs", 0),
        "arena_kib": manifest.get("arena_estimate_bytes", 0) / 1024.0,
        "host_latency_mean_ms": record["host_latency_ms"]["mean_ms"],
        "host_latency_p95_ms": record["host_latency_ms"]["p95_ms"],
        "train_seconds": record["train_seconds"],
        "class_weight": record["class_weight"],
    }


def _predictions_path(
    variant: str, model_name: str, seed: int, precision: str
) -> Path:
    return (
        config.RUNS_DIR
        / variant
        / model_name
        / f"seed{seed}"
        / f"predictions_{precision}.npy"
    )


def _load_predictions(
    variant: str, model_name: str, seed: int, precision: str
) -> np.ndarray | None:
    path = _predictions_path(variant, model_name, seed, precision)
    if not path.exists():
        return None
    return np.load(path)


def _paired_comparison(df) -> "pd.DataFrame":
    """Paired baseline-vs-improved test over the five seeds.

    Both variants see the same test windows, so the per-seed metrics are paired
    and a paired t-test is the right default.  With five seeds the test has low
    power; the sign count is reported alongside so the reader can judge whether
    an effect is consistent rather than carried by one seed.
    """
    import pandas as pd
    from scipy.stats import ttest_rel

    paired_metrics = (
        "accuracy",
        "macro_f1",
        "static_macro_f1",
        "sitting_f1",
        "standing_f1",
        "sitting_recall",
        "standing_recall",
    )
    rows = []
    for precision in ("float32", "int8"):
        for model_name in config.MODEL_NAMES:
            base = df[
                (df["variant"] == "baseline")
                & (df["model"] == model_name)
                & (df["precision"] == precision)
            ].sort_values("seed")
            improved = df[
                (df["variant"] == "improved")
                & (df["model"] == model_name)
                & (df["precision"] == precision)
            ].sort_values("seed")
            seeds = sorted(set(base["seed"]) & set(improved["seed"]))
            if len(seeds) < 2:
                continue
            base = base.set_index("seed").loc[seeds]
            improved = improved.set_index("seed").loc[seeds]
            for metric in paired_metrics:
                a = base[metric].to_numpy(dtype=np.float64)
                b = improved[metric].to_numpy(dtype=np.float64)
                delta = b - a
                if np.allclose(delta, delta[0]) and np.isclose(delta.std(), 0.0):
                    t_stat, p_value = float("nan"), float("nan")
                else:
                    result = ttest_rel(b, a)
                    t_stat, p_value = float(result.statistic), float(result.pvalue)
                rows.append(
                    {
                        "precision": precision,
                        "model": model_name,
                        "metric": metric,
                        "n_seeds": len(seeds),
                        "baseline_mean": float(a.mean()),
                        "improved_mean": float(b.mean()),
                        "delta_mean": float(delta.mean()),
                        "delta_std": float(delta.std(ddof=1)),
                        "seeds_improved": int((delta > 0).sum()),
                        "seeds_worse": int((delta < 0).sum()),
                        "paired_t": t_stat,
                        "paired_p": p_value,
                    }
                )
    return pd.DataFrame(rows)


def _mcnemar_table(seeds: list[int]) -> "pd.DataFrame":
    """Per-seed McNemar test between baseline and improved predictions."""
    import pandas as pd

    raw = data.load_raw()
    y_test = raw["y_test"].astype(np.int64)
    rows = []
    for precision in ("float32", "int8"):
        for model_name in config.MODEL_NAMES:
            for seed in seeds:
                base = _load_predictions("baseline", model_name, seed, precision)
                improved = _load_predictions("improved", model_name, seed, precision)
                if base is None or improved is None:
                    continue
                result = metrics.mcnemar(y_test, base, improved)
                before = metrics.classification_metrics(y_test, base)
                after = metrics.classification_metrics(y_test, improved)
                rows.append(
                    {
                        "precision": precision,
                        "model": model_name,
                        "seed": seed,
                        "baseline_errors": int((base != y_test).sum()),
                        "improved_errors": int((improved != y_test).sum()),
                        "baseline_static_macro_f1": before["static_macro_f1"],
                        "improved_static_macro_f1": after["static_macro_f1"],
                        **result,
                    }
                )
    return pd.DataFrame(rows)


def cmd_aggregate(args: argparse.Namespace) -> int:
    import pandas as pd

    _ensure_results()
    records = _load_run_records()
    if not records:
        print("No run records found under", config.RUNS_DIR)
        return 1

    rows = [_metric_row(record) for record in records]
    df = pd.DataFrame(rows)
    df = df.sort_values(["variant", "model", "precision", "seed"])
    per_run = config.RESULTS_DIR / "per_run.csv"
    df.to_csv(per_run, index=False)
    print(f"Wrote {per_run} ({len(df)} rows)")

    group_cols = ["variant", "model", "precision"]
    summary_metrics = [
        "accuracy",
        "macro_f1",
        "static_macro_f1",
        "sitting_f1",
        "standing_f1",
        "sitting_recall",
        "standing_recall",
    ]
    summary_rows = []
    for keys, group in df.groupby(group_cols, sort=False):
        row = dict(zip(group_cols, keys))
        row["n_seeds"] = int(group["seed"].nunique())
        for metric in summary_metrics:
            stats = metrics.summary_stats(group[metric].values)
            for stat_name, value in stats.items():
                row[f"{metric}_{stat_name}"] = value
        for metric in (
            "params",
            "size_kib",
            "macs",
            "arena_kib",
            "host_latency_mean_ms",
            "train_seconds",
        ):
            row[f"{metric}_mean"] = float(group[metric].mean())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary_path = config.RESULTS_DIR / "summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Wrote {summary_path} ({len(summary)} rows)")

    # Focused SITTING/STANDING table.
    focus_cols = ["variant", "model", "precision"]
    focus_rows = []
    for keys, group in df.groupby(focus_cols, sort=False):
        row = dict(zip(focus_cols, keys))
        for metric in (
            "sitting_f1",
            "standing_f1",
            "sitting_recall",
            "standing_recall",
            "static_macro_f1",
            "sitting_to_standing",
            "standing_to_sitting",
        ):
            stats = metrics.summary_stats(group[metric].values)
            row[f"{metric}_mean"] = stats["mean"]
            row[f"{metric}_std"] = stats["std"]
        focus_rows.append(row)
    focus = pd.DataFrame(focus_rows)
    focus_path = config.RESULTS_DIR / "sitting_standing.csv"
    focus.to_csv(focus_path, index=False)
    print(f"Wrote {focus_path}")

    manifest_rows = []
    for record in records:
        manifest = record.get("manifest", {})
        manifest_rows.append(
            {
                "variant": record["variant"],
                "model": record["model"],
                "seed": record["seed"],
                "precision": record["precision"],
                "params": manifest.get("params"),
                "size_bytes": manifest.get("size_bytes"),
                "macs": manifest.get("macs"),
                "arena_estimate_bytes": manifest.get("arena_estimate_bytes"),
                "ops": "|".join(manifest.get("ops", [])),
                "conv_dilations": str(manifest.get("conv_dilations", [])),
                "inputs": str(manifest.get("inputs", [])),
                "outputs": str(manifest.get("outputs", [])),
            }
        )
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = config.RESULTS_DIR / "model_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    print(f"Wrote {manifest_path}")

    comparison = _paired_comparison(df)
    comparison_path = config.RESULTS_DIR / "comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    print(f"Wrote {comparison_path} ({len(comparison)} rows)")

    seeds = sorted(int(v) for v in df["seed"].unique())
    mcnemar_df = _mcnemar_table(seeds)
    mcnemar_path = config.RESULTS_DIR / "comparison_mcnemar.csv"
    mcnemar_df.to_csv(mcnemar_path, index=False)
    print(f"Wrote {mcnemar_path} ({len(mcnemar_df)} rows)")

    _make_plots(df, summary)
    _write_summary_markdown(summary, comparison, mcnemar_df)
    return 0


def _make_plots(df, summary) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 200,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    colors = {"baseline": "#6b7280", "improved": "#2563eb"}
    model_labels = {
        "dws_cnn": "DWS-CNN",
        "res_se_cnn": "Res-SE-CNN",
        "cnn_gru": "CNN-GRU",
        "dilated_tcn": "Dilated TCN",
        "ms_dws_tcn": "MS-DWS-TCN",
    }

    int8 = summary[summary["precision"] == "int8"]
    for metric, filename, title in (
        ("accuracy", "accuracy_by_model.png", "Int8 accuracy (mean +/- SD, 5 seeds)"),
        ("macro_f1", "macro_f1_by_model.png", "Int8 macro F1 (mean +/- SD, 5 seeds)"),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        x = np.arange(len(config.MODEL_NAMES))
        width = 0.38
        for offset, variant in ((-width / 2, "baseline"), (width / 2, "improved")):
            subset = int8[int8["variant"] == variant].set_index("model").reindex(
                config.MODEL_NAMES
            )
            ax.bar(
                x + offset,
                subset[f"{metric}_mean"],
                width,
                yerr=subset[f"{metric}_std"],
                capsize=3,
                label=variant,
                color=colors[variant],
                alpha=0.9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([model_labels[m] for m in config.MODEL_NAMES])
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(title)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(config.PLOTS_DIR / filename)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    for ax, metric, title in (
        (axes[0], "sitting_f1", "SITTING F1"),
        (axes[1], "standing_f1", "STANDING F1"),
    ):
        x = np.arange(len(config.MODEL_NAMES))
        width = 0.38
        for offset, variant in ((-width / 2, "baseline"), (width / 2, "improved")):
            subset = int8[int8["variant"] == variant].set_index("model").reindex(
                config.MODEL_NAMES
            )
            ax.bar(
                x + offset,
                subset[f"{metric}_mean"],
                width,
                yerr=subset[f"{metric}_std"],
                capsize=3,
                label=variant,
                color=colors[variant],
                alpha=0.9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([model_labels[m] for m in config.MODEL_NAMES], rotation=20)
        ax.set_title(title)
    axes[0].set_ylabel("F1")
    axes[0].legend(frameon=False)
    fig.suptitle("SITTING / STANDING F1, int8, mean +/- SD", y=1.02)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "sitting_standing_f1.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    per_seed = df[df["precision"] == "int8"]
    for variant in ("baseline", "improved"):
        subset = per_seed[per_seed["variant"] == variant]
        offsets = np.arange(len(config.MODEL_NAMES))
        for i, model_name in enumerate(config.MODEL_NAMES):
            values = subset[subset["model"] == model_name]["static_macro_f1"].values
            jitter = np.linspace(-0.06, 0.06, len(values))
            ax.scatter(
                np.full(len(values), i) + jitter,
                values,
                s=18,
                color=colors[variant],
                alpha=0.8,
                label=variant if i == 0 else None,
            )
    ax.set_xticks(np.arange(len(config.MODEL_NAMES)))
    ax.set_xticklabels([model_labels[m] for m in config.MODEL_NAMES])
    ax.set_ylabel("Static macro F1")
    ax.set_title("Per-seed SITTING/STANDING macro F1, int8")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "per_seed_variability.png")
    plt.close(fig)

    # Seed-42 confusion matrices for int8.
    n_models = len(config.MODEL_NAMES)
    fig, axes = plt.subplots(2, n_models, figsize=(3.0 * n_models, 5.6), squeeze=False)
    for row, variant in enumerate(("baseline", "improved")):
        for col, model_name in enumerate(config.MODEL_NAMES):
            path = (
                config.RUNS_DIR
                / variant
                / model_name
                / "seed42"
                / "metrics_int8.json"
            )
            record = utils.read_json(path)
            ax = axes[row, col]
            if record:
                cm = np.asarray(record["test_metrics"]["confusion_matrix"])
                ax.imshow(cm, cmap="Blues")
                for i in range(config.NUM_CLASSES):
                    for j in range(config.NUM_CLASSES):
                        ax.text(
                            j,
                            i,
                            str(int(cm[i, j])),
                            ha="center",
                            va="center",
                            fontsize=7,
                            color="white" if cm[i, j] > cm.max() / 2 else "black",
                        )
                ax.set_title(f"{variant}\n{model_labels[model_name]}", fontsize=8)
            else:
                ax.set_title(f"{variant}\n{model_labels[model_name]}\n(missing)")
            ax.set_xticks(range(config.NUM_CLASSES))
            ax.set_yticks(range(config.NUM_CLASSES))
            ax.set_xticklabels([a[:3] for a in config.ACTIVITIES], rotation=45, fontsize=6)
            ax.set_yticklabels([a[:3] for a in config.ACTIVITIES], fontsize=6)
    fig.suptitle("Int8 confusion matrices, seed 42 (rows: true, columns: predicted)")
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "confusion_matrices_int8.png")
    plt.close(fig)

    # Host latency vs MACs.
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for variant in ("baseline", "improved"):
        subset = per_seed[per_seed["variant"] == variant]
        ax.scatter(
            subset["macs"],
            subset["host_latency_mean_ms"],
            label=variant,
            color=colors[variant],
            alpha=0.8,
        )
        for _, row in subset.iterrows():
            if row["seed"] == 42:
                ax.annotate(
                    model_labels[row["model"]],
                    (row["macs"], row["host_latency_mean_ms"]),
                    fontsize=6,
                    xytext=(3, 3),
                    textcoords="offset points",
                )
    ax.set_xlabel("MACs from flatbuffer")
    ax.set_ylabel("Host TFLite Invoke (ms)")
    ax.set_title("Host latency vs arithmetic cost, int8")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "latency_vs_macs.png")
    plt.close(fig)


def _fmt_p(value: float) -> str:
    if value != value:  # NaN
        return "n/a"
    if value < 1e-3:
        return f"{value:.1e}"
    return f"{value:.3f}"


def _write_summary_markdown(summary, comparison=None, mcnemar_df=None) -> None:
    int8 = summary[summary["precision"] == "int8"].copy()
    float32 = summary[summary["precision"] == "float32"].copy()
    selected = utils.read_json(config.SWEEP_DIR / "selected_weight.json", {})
    bias_details = utils.read_json(config.SWEEP_DIR / "bias_details.json", {})
    weight = float(selected.get("selected_weight", config.DEFAULT_CLASS_WEIGHT))
    bias_bits = []
    for model_name in config.MODEL_NAMES:
        detail = bias_details.get(model_name, {})
        cv = detail.get("cross_validation", {})
        if cv:
            bias_bits.append(
                f"{model_name} "
                f"{'accepted' if cv.get('accepted') else 'rejected'} "
                f"({cv.get('mean_holdout_gain', 0.0):+.4f})"
            )
        elif bias_details:
            bias_bits.append(f"{model_name} not gated (no validation logits)")
    lines = [
        "# HAR6 host results",
        "",
        "Six channels (`total_acc_x/y/z`, `body_gyro_x/y/z`), 128-sample windows,",
        "official 2,947-window subject-disjoint test set, seeds 42-46.",
        "Mean over five seeds. Generated by `python -m har6.cli aggregate`.",
        "",
        "## Variant definition",
        "",
        f"* SITTING/STANDING class weight selected on validation: **{weight:.2f}**"
        + (" (no reweighting)." if abs(weight - 1.0) < 1e-9 else "."),
        "* Posture logit bias, leave-one-subject-out gate: "
        + ("; ".join(bias_bits) if bias_bits else "not fitted")
        + ".",
        "* Therefore the improved variant differs from the baseline by the",
        "  twelve-value statistics branch (per-channel mean and standard",
        "  deviation over the window).",
        "",
        "## Int8, full test set",
        "",
        "| variant | model | accuracy | macro F1 | S/St macro F1 | SITTING F1 | STANDING F1 | SITTING recall | STANDING recall | params | int8 KiB | arena KiB | host ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, row in int8.sort_values(["model", "variant"]).iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["variant"]),
                    str(row["model"]),
                    f"{row['accuracy_mean']:.4f}",
                    f"{row['macro_f1_mean']:.4f}",
                    f"{row['static_macro_f1_mean']:.4f}",
                    f"{row['sitting_f1_mean']:.4f}",
                    f"{row['standing_f1_mean']:.4f}",
                    f"{row['sitting_recall_mean']:.4f}",
                    f"{row['standing_recall_mean']:.4f}",
                    f"{int(row['params_mean'])}",
                    f"{row['size_kib_mean']:.1f}",
                    f"{row['arena_kib_mean']:.1f}",
                    f"{row['host_latency_mean_ms_mean']:.3f}",
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## Float32 reference",
        "",
        "| variant | model | accuracy | macro F1 | S/St macro F1 | SITTING F1 | STANDING F1 | float32 KiB |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, row in float32.sort_values(["model", "variant"]).iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["variant"]),
                    str(row["model"]),
                    f"{row['accuracy_mean']:.4f}",
                    f"{row['macro_f1_mean']:.4f}",
                    f"{row['static_macro_f1_mean']:.4f}",
                    f"{row['sitting_f1_mean']:.4f}",
                    f"{row['standing_f1_mean']:.4f}",
                    f"{row['size_kib_mean']:.1f}",
                ]
            )
            + " |"
        )

    if comparison is not None and len(comparison):
        picked = comparison[
            (comparison["precision"] == "int8")
            & (comparison["metric"].isin(["static_macro_f1", "accuracy", "sitting_f1", "standing_f1"]))
        ]
        lines += [
            "",
            "## Improved minus baseline, paired over seeds (int8)",
            "",
            "`delta` is the mean paired difference over the five seeds; `t/p` is a",
            "two-sided paired t-test on those five pairs (n=5, low power).",
            "",
            "| model | metric | delta | SD of delta | seeds better | paired t | p |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, row in picked.sort_values(["model", "metric"]).iterrows():
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(row["model"]),
                        str(row["metric"]),
                        f"{row['delta_mean']:+.4f}",
                        f"{row['delta_std']:.4f}",
                        f"{int(row['seeds_improved'])}/{int(row['n_seeds'])}",
                        "n/a" if row["paired_t"] != row["paired_t"] else f"{row['paired_t']:+.2f}",
                        _fmt_p(row["paired_p"]),
                    ]
                )
                + " |"
            )

    if mcnemar_df is not None and len(mcnemar_df):
        subset = mcnemar_df[mcnemar_df["precision"] == "int8"]
        lines += [
            "",
            "## McNemar, baseline vs improved on the same windows (int8)",
            "",
            "| model | seeds favouring improved | exact p per seed |",
            "|---|---|---|",
        ]
        for model_name in config.MODEL_NAMES:
            rows = subset[subset["model"] == model_name]
            if not len(rows):
                continue
            favour = int((rows["improved_errors"] < rows["baseline_errors"]).sum())
            p_values = ", ".join(_fmt_p(float(v)) for v in rows.sort_values("seed")["p_value"])
            lines.append(f"| {model_name} | {favour}/{len(rows)} | {p_values} |")

    lines += [
        "",
        "## Artifacts",
        "",
        "* `per_run.csv` — every model, variant, seed and precision.",
        "* `summary.csv` — mean, SD and 95% percentile CI per cell.",
        "* `sitting_standing.csv` — SITTING/STANDING focus table.",
        "* `comparison.csv`, `comparison_mcnemar.csv` — paired statistics.",
        "* `model_manifest.csv` — params, size, MACs, arena bound, op set.",
        "* `plots/` — bar charts, per-seed spread, confusion matrices, latency.",
        "",
        "Host latency is batch-1 `Invoke()` on this development machine and is a",
        "sanity check only. It is not a device measurement.",
    ]
    (config.RESULTS_DIR / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_status(args: argparse.Namespace) -> int:
    done = list(config.RUNS_DIR.rglob("done.json"))
    print(f"Completed runs: {len(done)}")
    for path in sorted(done):
        record = utils.read_json(path)
        if record:
            print(
                f"  {record['variant']:8s} {record['model']:12s} "
                f"seed{record['seed']}  train={record['train_seconds']/60:.1f} min"
            )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    checked, failures = verify.verify_all(config.RESULTS_DIR)
    if failures:
        print(f"\n{len(failures)} failure(s) across {len(checked)} files.")
        return 1
    print(f"\nAll {len(checked)} model(s) passed.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HAR6 six-channel benchmark")
    sub = parser.add_subparsers(dest="command", required=True)

    smoke = sub.add_parser("smoke", help="3-epoch end-to-end validation run")
    smoke.add_argument("--epochs", type=int, default=3)
    smoke.add_argument("--seed", type=int, default=42)
    smoke.set_defaults(func=cmd_smoke)

    sweep = sub.add_parser("sweep", help="validation-only class-weight sweep")
    sweep.add_argument("--epochs", type=int, default=30)
    sweep.add_argument("--seed", type=int, default=config.SWEEP_SEED)
    sweep.set_defaults(func=cmd_sweep)

    refit = sub.add_parser(
        "refit-bias", help="re-fit the posture bias from saved validation logits"
    )
    refit.add_argument("--seed", type=int, default=config.SWEEP_SEED)
    refit.set_defaults(func=cmd_refit_bias)

    run = sub.add_parser("run", help="full 5-seed train/export/evaluate matrix")
    run.add_argument("--seeds", default="42-46")
    run.add_argument("--variants", default="baseline,improved")
    run.add_argument("--models", default="all")
    run.add_argument("--epochs", type=int, default=config.EPOCHS)
    run.add_argument("--force", action="store_true")
    run.set_defaults(func=cmd_run)

    aggregate = sub.add_parser("aggregate", help="tables and plots from run records")
    aggregate.set_defaults(func=cmd_aggregate)

    status = sub.add_parser("status", help="show completed runs")
    status.set_defaults(func=cmd_status)

    verify_cmd = sub.add_parser("verify", help="run all artifact gates")
    verify_cmd.set_defaults(func=cmd_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
