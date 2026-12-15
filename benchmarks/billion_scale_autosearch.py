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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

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


def _auc_model(
    train: np.ndarray,
    test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    seed: int,
) -> float:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    model.fit(train, y_train)
    score = model.predict_proba(test)[:, 1]
    return float(roc_auc_score(y_test, score))


def quality_metrics(
    fe: AceFeatureEngineer,
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
) -> dict[str, float | int]:
    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y[train_idx]
    y_test = y[test_idx]

    generated_train = np.asarray(fe.fit_transform(X_train, y_train), dtype=np.float64)
    generated_test = np.asarray(fe.transform(X_test), dtype=np.float64)

    plan = fe.feature_plan()
    dependency_indices = sorted(
        {
            int(index)
            for inputs in plan.get("inputs", pd.Series(dtype=object))
            for index in (inputs if isinstance(inputs, (list, tuple)) else [])
        }
    )
    if not dependency_indices:
        dependency_indices = list(range(min(X.shape[1], 1)))

    raw_train = X_train.iloc[:, dependency_indices].to_numpy(
        dtype=np.float64,
        copy=False,
    )
    raw_test = X_test.iloc[:, dependency_indices].to_numpy(
        dtype=np.float64,
        copy=False,
    )
    raw_train = np.nan_to_num(raw_train, nan=0.0, posinf=0.0, neginf=0.0)
    raw_test = np.nan_to_num(raw_test, nan=0.0, posinf=0.0, neginf=0.0)
    generated_train = np.nan_to_num(
        generated_train, nan=0.0, posinf=0.0, neginf=0.0
    )
    generated_test = np.nan_to_num(
        generated_test, nan=0.0, posinf=0.0, neginf=0.0
    )

    dependency_auc = _auc_model(
        raw_train,
        raw_test,
        y_train,
        y_test,
        seed,
    )
    generated_auc = _auc_model(
        generated_train,
        generated_test,
        y_train,
        y_test,
        seed,
    )
    combined_auc = _auc_model(
        np.column_stack((raw_train, generated_train)),
        np.column_stack((raw_test, generated_test)),
        y_train,
        y_test,
        seed,
    )
    return {
        "dependency_count": len(dependency_indices),
        "dependency_auc": dependency_auc,
        "generated_auc": generated_auc,
        "combined_auc": combined_auc,
    }


def candidate_configs() -> list[dict]:
    return [
        {"effort": "fast", "max_features": 24},
        {"effort": "fast", "max_features": 48},
        {"effort": "fast", "max_features": 96},
        {"effort": "balanced", "max_features": 48},
        {"effort": "balanced", "max_features": 96},
        {"effort": "balanced", "max_features": 160},
        {"effort": "full", "max_features": 96},
    ]


def search(
    X: pd.DataFrame,
    y: np.ndarray,
    table: pa.Table,
    args: argparse.Namespace,
) -> tuple[dict, list[dict], float]:
    train_idx, test_idx = train_test_split(
        np.arange(len(X)),
        test_size=0.25,
        random_state=args.seed,
        stratify=y,
    )
    full_train = np.nan_to_num(
        X.iloc[train_idx].to_numpy(dtype=np.float64, copy=False),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    full_test = np.nan_to_num(
        X.iloc[test_idx].to_numpy(dtype=np.float64, copy=False),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    full_raw_auc = _auc_model(
        full_train,
        full_test,
        y[train_idx],
        y[test_idx],
        args.seed,
    )

    experiments: list[dict] = []
    best: dict | None = None
    for index, cfg in enumerate(candidate_configs(), start=1):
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
        quality = quality_metrics(
            fe,
            X,
            y,
            train_idx,
            test_idx,
            args.seed,
        )
        scale = fe.benchmark_scale_arrow(
            table,
            target_rows=args.target_rows,
            target_columns=args.columns,
            probe_rows=args.probe_rows,
            execute_if_estimated_under=args.execute_if_estimated_under,
        )
        materialized_estimate = float(scale["estimated_target_seconds"])
        fused_estimate = float(
            scale.get(
                "fused_sink_estimated_target_seconds",
                materialized_estimate,
            )
        )
        quality_delta = float(quality["combined_auc"]) - full_raw_auc
        quality_gate = quality_delta >= -0.002
        within_gate = fused_estimate <= args.target_seconds
        feasible = quality_gate and within_gate

        # The objective deliberately makes quality the hard constraint.
        # Latency only ranks plans once predictive quality is preserved.
        latency_penalty = 0.002 * math.log1p(
            max(fused_estimate / max(args.target_seconds, 1e-9) - 1.0, 0.0)
        )
        objective = float(quality["combined_auc"]) - latency_penalty
        row = {
            "experiment": index,
            **cfg,
            "full_raw_auc": full_raw_auc,
            "dependency_auc": float(quality["dependency_auc"]),
            "generated_auc": float(quality["generated_auc"]),
            "combined_auc": float(quality["combined_auc"]),
            "combined_minus_full_raw_auc": quality_delta,
            "quality_gate": quality_gate,
            "dependency_count": int(quality["dependency_count"]),
            "generated_features": len(fe.generated_feature_names_),
            "generated_feature_names": list(fe.generated_feature_names_),
            "feature_plan": fe.feature_plan().to_dict(orient="records"),
            "estimated_target_seconds": materialized_estimate,
            "fused_sink_estimated_target_seconds": fused_estimate,
            "rows_per_second": float(scale["rows_per_second"]),
            "fused_sink_rows_per_second": float(
                scale.get("fused_sink_rows_per_second", scale["rows_per_second"])
            ),
            "effective_target_cells_per_second": float(
                scale["effective_target_cells_per_second"]
            ),
            "required_input_columns": int(scale["required_input_columns"]),
            "zero_copy_ratio": float(scale["zero_copy_ratio"]),
            "avoided_input_bytes": int(scale["avoided_input_bytes"]),
            "best_batch_rows": int(scale["best_batch_rows"]),
            "measured_target_seconds": scale.get("measured_target_seconds"),
            "within_latency_gate": within_gate,
            "feasible": feasible,
            "objective": objective,
            "search_seconds": time.perf_counter() - started,
            "scale": scale,
        }
        experiments.append(row)
        if best is None:
            best = row
        else:
            best_feasible = bool(best["feasible"])
            if feasible and not best_feasible:
                best = row
            elif feasible == best_feasible and (
                objective > best["objective"] + 1e-12
                or (
                    abs(objective - best["objective"]) <= 1e-12
                    and fused_estimate
                    < best["fused_sink_estimated_target_seconds"]
                )
            ):
                best = row
        print(json.dumps({k: v for k, v in row.items() if k != "scale"}), flush=True)
    assert best is not None
    return best, experiments, full_raw_auc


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
    best, experiments, full_raw_auc = search(X, y, table, args)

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
        "quality_reference": {
            "full_raw_500_auc": full_raw_auc,
            "allowed_auc_drop": 0.002,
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
