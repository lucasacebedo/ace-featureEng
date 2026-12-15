"""Real-data billion-scale autosearch benchmark.

Uses OpenML MNIST (dataset 554), a real 70k x 784 handwritten-digit dataset,
selects 500 non-constant numeric input columns, and benchmarks a logical
1B x 500 workload without materializing or copying a 4 TB target dataset.

The target rows are replayed from real Arrow record batches inside Rust. The
engine first probes small workloads and tunes batch size. Full 1B execution is
only attempted when the probe projects a runtime below the configured gate.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import openml
import pandas as pd
import pyarrow as pa
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from ace_feature_eng import AceFeatureEngineer, __version__


def real_arrow_table(frame: pd.DataFrame) -> pa.Table:
    """Create an Arrow table from pandas numeric buffers outside timed execution."""
    arrays = {}
    for name in frame.columns:
        values = frame[name].to_numpy(copy=False)
        arrays[str(name)] = pa.array(values, from_pandas=True)
    return pa.table(arrays)


def load_real_openml(dataset_id: int, columns: int) -> tuple[pd.DataFrame, np.ndarray]:
    dataset = openml.datasets.get_dataset(dataset_id, download_data=True)
    X, y, _, _ = dataset.get_data(
        dataset_format="dataframe",
        target=dataset.default_target_attribute,
    )
    if y is None:
        raise RuntimeError("OpenML dataset has no target")
    numeric = X.select_dtypes(include=[np.number])
    if numeric.shape[1] < columns:
        raise RuntimeError(
            f"Dataset {dataset_id} has only {numeric.shape[1]} numeric columns; "
            f"{columns} required"
        )
    sample = numeric.iloc[: min(len(numeric), 8192)]
    variances = sample.var(axis=0, skipna=True).sort_values(ascending=False)
    keep = [str(name) for name in variances.index if np.isfinite(variances[name]) and variances[name] > 0]
    if len(keep) < columns:
        raise RuntimeError(f"Only {len(keep)} non-constant numeric columns available")
    frame = numeric.loc[:, keep[:columns]].reset_index(drop=True)
    labels = LabelEncoder().fit_transform(np.asarray(y))
    return frame, labels.astype(np.int32, copy=False)


def binary_subset(
    X: pd.DataFrame,
    y: np.ndarray,
    classes: tuple[int, int],
) -> tuple[pd.DataFrame, np.ndarray]:
    mask = np.isin(y, classes)
    Xb = X.loc[mask].reset_index(drop=True)
    yb = (y[mask] == classes[1]).astype(np.int8)
    return Xb, yb


def quality_auc(
    fe: AceFeatureEngineer,
    X: pd.DataFrame,
    y: np.ndarray,
    seed: int,
) -> float:
    train_idx, test_idx = train_test_split(
        np.arange(len(X)),
        test_size=0.25,
        random_state=seed,
        stratify=y,
    )
    train = fe.fit_transform(X.iloc[train_idx].reset_index(drop=True), y[train_idx])
    test = fe.transform(X.iloc[test_idx].reset_index(drop=True))
    model = LogisticRegression(max_iter=500, random_state=seed)
    model.fit(np.asarray(train), y[train_idx])
    score = model.predict_proba(np.asarray(test))[:, 1]
    return float(roc_auc_score(y[test_idx], score))


def candidate_configs(only_config: str | None = None) -> list[dict]:
    configs = [
        {"effort": "fast", "max_features": 24},
        {"effort": "fast", "max_features": 48},
        {"effort": "fast", "max_features": 96},
        {"effort": "balanced", "max_features": 48},
        {"effort": "balanced", "max_features": 96},
        {"effort": "balanced", "max_features": 160},
        {"effort": "full", "max_features": 96},
    ]
    if only_config is None:
        return configs
    effort, raw_width = only_config.split(":", 1)
    width = int(raw_width)
    selected = [
        cfg for cfg in configs
        if cfg["effort"] == effort and cfg["max_features"] == width
    ]
    if not selected:
        raise ValueError(f"Unknown --only-config {only_config!r}")
    return selected


def search(
    X: pd.DataFrame,
    y: np.ndarray,
    table: pa.Table,
    args: argparse.Namespace,
) -> tuple[dict, list[dict]]:
    experiments: list[dict] = []
    best: dict | None = None
    for index, cfg in enumerate(candidate_configs(args.only_config), start=1):
        started = time.perf_counter()
        fe = AceFeatureEngineer(
            backend="rust",
            effort=cfg["effort"],
            max_wait_seconds=None,
            max_memory_mb=2048,
            max_features=cfg["max_features"],
            keep_original=False,
            output="numpy",
            quality_filter=True,
            random_state=args.seed,
        )
        auc = quality_auc(fe, X, y, args.seed)
        scale = fe.benchmark_scale_arrow(
            table,
            target_rows=args.target_rows,
            target_columns=args.columns,
            probe_rows=args.probe_rows,
            execute_if_estimated_under=args.execute_if_estimated_under,
        )
        estimated = float(scale["estimated_target_seconds"])
        within_gate = estimated <= args.target_seconds
        # Quality dominates among feasible plans. Outside the latency gate,
        # penalise logarithmically so the loop naturally moves toward faster
        # plans without accepting a large predictive-quality regression.
        objective = auc - 0.01 * math.log1p(
            max(estimated / max(args.target_seconds, 1e-9) - 1.0, 0.0)
        )
        row = {
            "experiment": index,
            **cfg,
            "auc": auc,
            "generated_features": len(fe.generated_feature_names_),
            "generated_feature_names": list(fe.generated_feature_names_),
            "feature_plan": fe.feature_plan().to_dict(orient="records"),
            "estimated_target_seconds": estimated,
            "rows_per_second": float(scale["rows_per_second"]),
            "effective_target_cells_per_second": float(
                scale["effective_target_cells_per_second"]
            ),
            "required_input_columns": int(scale["required_input_columns"]),
            "zero_copy_ratio": float(scale["zero_copy_ratio"]),
            "avoided_input_bytes": int(scale["avoided_input_bytes"]),
            "best_batch_rows": int(scale["best_batch_rows"]),
            "measured_target_seconds": scale.get("measured_target_seconds"),
            "within_latency_gate": within_gate,
            "objective": objective,
            "search_seconds": time.perf_counter() - started,
            "scale": scale,
        }
        experiments.append(row)
        if best is None:
            best = row
        else:
            best_feasible = bool(best["within_latency_gate"])
            replace_best = (
                within_gate
                and not best_feasible
            ) or (
                within_gate == best_feasible
                and (
                    objective > best["objective"] + 1e-12
                    or (
                        abs(objective - best["objective"]) <= 1e-12
                        and estimated < best["estimated_target_seconds"]
                    )
                )
            )
            if replace_best:
                best = row
        print(json.dumps({k: v for k, v in row.items() if k != "scale"}), flush=True)
    assert best is not None
    return best, experiments


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", type=int, default=554)
    parser.add_argument("--columns", type=int, default=500)
    parser.add_argument("--target-rows", type=int, default=1_000_000_000)
    parser.add_argument("--probe-rows", type=int, default=1_000_000)
    parser.add_argument("--target-seconds", type=float, default=10.0)
    parser.add_argument("--execute-if-estimated-under", type=float, default=10.0)
    parser.add_argument("--binary-classes", default="3,5")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument(
        "--only-config",
        default=None,
        help="Run one autosearch configuration, e.g. full:96.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/billion_scale.json"),
    )
    args = parser.parse_args()

    classes = tuple(int(v.strip()) for v in args.binary_classes.split(","))
    if len(classes) != 2:
        raise ValueError("--binary-classes requires exactly two class ids")

    X_all, y_all = load_real_openml(args.dataset_id, args.columns)
    X, y = binary_subset(X_all, y_all, (classes[0], classes[1]))
    if len(X) < 1000:
        raise RuntimeError("Binary subset is too small for a stable benchmark")

    # Arrow construction is source normalization and intentionally outside the
    # measured engine path. The Rust benchmark borrows these buffers thereafter.
    # Use the full 70k-row real source for scale calibration so record batches
    # are representative of a large scan. The binary subset is used only for
    # predictive-quality fitting; the fitted recipe applies to the same 500
    # source columns in the full OpenML dataset.
    table = real_arrow_table(X_all)
    best, experiments = search(X, y, table, args)

    theoretical_bytes = args.target_rows * args.columns * 8
    payload = {
        "environment": {
            "ace_feature_eng_version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "source": {
            "openml_dataset_id": args.dataset_id,
            "source_rows": len(X_all),
            "binary_benchmark_rows": len(X),
            "source_numeric_columns_used": args.columns,
            "binary_classes": list(classes),
            "real_data": True,
        },
        "target": {
            "rows": args.target_rows,
            "columns": args.columns,
            "cells": args.target_rows * args.columns,
            "theoretical_float64_bytes": theoretical_bytes,
            "materialized": False,
            "latency_goal_seconds": args.target_seconds,
        },
        "best": {k: v for k, v in best.items() if k != "scale"},
        "best_scale": best["scale"],
        "experiments": experiments,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("RESULT=" + str(args.output))
    print(json.dumps(payload["best"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
