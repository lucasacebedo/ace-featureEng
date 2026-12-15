"""Multi-OpenML billion-scale derived-variable benchmark.

The suite reads bounded real Arrow replay blocks directly from OpenML Parquet
sources using HTTP range requests and column projection. It never materializes
the logical 1B x 500 target.

For every dataset it measures:
1. full derived graph: all planned outputs (up to full-policy cap) evaluated
   by the fused Rust kernel and immediately reduced, with no output matrix;
2. selected graph: predictive quality-selected outputs, both fused-kernel and
   materialized Arrow throughput;
3. real source cardinality and zero-copy coverage.

The target is a reproducible engineering benchmark, not a leaderboard.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from collections import Counter
from pathlib import Path
from typing import Any

import fsspec
import numpy as np
import openml
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from ace_feature_eng import AceFeatureEngineer, __version__


DEFAULT_DATASETS = {
    554: "mnist_784",
    40996: "Fashion-MNIST",
    40927: "CIFAR_10",
    41081: "SVHN",
    41083: "Olivetti_Faces",
}


def _parquet_url(dataset: Any) -> str:
    for name in ("parquet_url", "_parquet_url"):
        value = getattr(dataset, name, None)
        if value:
            return str(value)
    raise RuntimeError(
        f"OpenML dataset {dataset.dataset_id} does not expose a Parquet URL"
    )


def _numeric_feature_names(dataset: Any, schema_names: list[str], target: str) -> list[str]:
    target_names = {part.strip() for part in str(target).split(",") if part.strip()}
    metadata: dict[str, tuple[int, int]] = {}
    features = getattr(dataset, "features", {}) or {}
    for index, feature in features.items():
        name = str(getattr(feature, "name", ""))
        if not name or name in target_names:
            continue
        data_type = str(getattr(feature, "data_type", "")).lower()
        if data_type not in {"numeric", "real", "integer"}:
            continue
        distinct = getattr(feature, "number_of_distinct_values", None)
        try:
            distinct_value = int(distinct) if distinct is not None else -1
        except Exception:
            distinct_value = -1
        metadata[name] = (distinct_value, int(index))

    names = [name for name in schema_names if name not in target_names and name in metadata]
    if not names:
        # Wide vision datasets are numeric in Parquet even if older OpenML
        # metadata omitted per-feature typing.
        names = [name for name in schema_names if name not in target_names]

    names.sort(
        key=lambda name: (
            metadata.get(name, (-1, 0))[0],
            -metadata.get(name, (-1, 0))[1],
        ),
        reverse=True,
    )
    return names


def _read_projected_replay_block(
    dataset_id: int,
    columns: int,
    physical_rows: int,
) -> tuple[pa.Table, np.ndarray, dict[str, Any]]:
    dataset = openml.datasets.get_dataset(dataset_id, download_data=False)
    target = str(dataset.default_target_attribute)
    url = _parquet_url(dataset)

    # HTTPFile implements seek/range reads. Parquet projection means only the
    # footer plus selected column chunks are fetched; the complete source is
    # never copied to local disk or RAM.
    with fsspec.open(
        url,
        mode="rb",
        block_size=8 * 1024 * 1024,
        cache_type="readahead",
    ) as handle:
        parquet = pq.ParquetFile(handle)
        schema_names = parquet.schema_arrow.names
        numeric = _numeric_feature_names(dataset, schema_names, target)
        if len(numeric) < columns:
            raise RuntimeError(
                f"OpenML {dataset_id} has only {len(numeric)} usable input columns; "
                f"{columns} required"
            )
        selected = numeric[:columns]
        target_names = [name.strip() for name in target.split(",") if name.strip()]
        target_name = next((name for name in target_names if name in schema_names), None)
        if target_name is None:
            raise RuntimeError(
                f"Target {target!r} is not present in OpenML {dataset_id} Parquet schema"
            )

        batches: list[pa.RecordBatch] = []
        target_chunks: list[pa.Array] = []
        rows = 0
        for batch in parquet.iter_batches(
            batch_size=min(8192, physical_rows),
            columns=selected + [target_name],
            use_threads=True,
        ):
            if rows >= physical_rows:
                break
            take = min(len(batch), physical_rows - rows)
            if take <= 0:
                break
            batch = batch.slice(0, take)
            target_chunks.append(batch.column(len(selected)))
            batches.append(batch.select(range(len(selected))))
            rows += take

        if rows == 0:
            raise RuntimeError(f"OpenML {dataset_id} produced no projected rows")

        table = pa.Table.from_batches(batches)
        target_array = pa.chunked_array(target_chunks).combine_chunks()
        y_raw = np.asarray(target_array.to_pylist(), dtype=object)

        cardinality_sample = table.slice(0, min(len(table), 8192))
        cardinalities = [
            int(pc.count_distinct(cardinality_sample.column(index)).as_py() or 0)
            for index in range(cardinality_sample.num_columns)
        ]
        finite_cardinality = [value for value in cardinalities if value > 0]
        source_rows = int(parquet.metadata.num_rows)
        source_columns = len(schema_names) - 1

    source = {
        "dataset_id": dataset_id,
        "name": str(getattr(dataset, "name", DEFAULT_DATASETS.get(dataset_id, dataset_id))),
        "parquet_url": url,
        "source_rows": source_rows,
        "source_columns": source_columns,
        "replay_rows": rows,
        "projected_columns": len(selected),
        "cardinality_sample_rows": len(cardinality_sample),
        "cardinality_min": min(finite_cardinality) if finite_cardinality else 0,
        "cardinality_median": float(np.median(finite_cardinality)) if finite_cardinality else 0.0,
        "cardinality_p90": float(np.quantile(finite_cardinality, 0.90)) if finite_cardinality else 0.0,
        "cardinality_max": max(finite_cardinality) if finite_cardinality else 0,
        "source_mode": "openml-parquet-http-range-projection",
        "selected_columns": selected,
    }
    return table, y_raw, source


def _binary_target(y_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
    encoded = LabelEncoder().fit_transform(y_raw)
    counts = Counter(encoded.tolist())
    classes = [item[0] for item in counts.most_common(2)]
    if len(classes) < 2:
        raise RuntimeError("Dataset needs at least two target classes")
    mask = np.isin(encoded, classes)
    y = (encoded[mask] == classes[1]).astype(np.int8)
    return mask, y, [str(value) for value in classes]


def _quality_auc(
    fe: AceFeatureEngineer,
    frame: pd.DataFrame,
    y: np.ndarray,
    seed: int,
) -> float:
    indices = np.arange(len(frame))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.25,
        random_state=seed,
        stratify=y,
    )
    train = fe.fit_transform(frame.iloc[train_idx].reset_index(drop=True), y[train_idx])
    test = fe.transform(frame.iloc[test_idx].reset_index(drop=True))
    model = LogisticRegression(max_iter=500, random_state=seed)
    model.fit(np.asarray(train), y[train_idx])
    score = model.predict_proba(np.asarray(test))[:, 1]
    return float(roc_auc_score(y[test_idx], score))


def _build_full_graph(frame: pd.DataFrame, seed: int) -> AceFeatureEngineer:
    fe = AceFeatureEngineer(
        backend="rust",
        effort="full",
        max_wait_seconds=None,
        max_memory_mb=2048,
        max_features=384,
        keep_original=False,
        output="numpy",
        quality_filter=False,
        random_state=seed,
    )
    fe.fit(frame)
    return fe


def _build_selected_graph(
    frame: pd.DataFrame,
    y: np.ndarray,
    seed: int,
) -> tuple[AceFeatureEngineer, float]:
    fe = AceFeatureEngineer(
        backend="rust",
        effort="full",
        max_wait_seconds=None,
        max_memory_mb=2048,
        max_features=96,
        keep_original=False,
        output="numpy",
        quality_filter=True,
        random_state=seed,
    )
    auc = _quality_auc(fe, frame, y, seed)
    # Refit on all bounded discovery rows before scale measurement.
    fe.fit(frame, y)
    return fe, auc


def benchmark_dataset(args: argparse.Namespace) -> dict[str, Any]:
    table, y_raw, source = _read_projected_replay_block(
        args.dataset_id,
        args.columns,
        args.physical_rows,
    )
    mask, y, binary_classes = _binary_target(y_raw)
    binary_table = table.filter(pa.array(mask))
    if len(binary_table) < 1000:
        raise RuntimeError(
            f"Only {len(binary_table)} rows remain after binary target selection"
        )

    # Pandas conversion exists only for bounded discovery/quality fitting.
    # Billion-scale execution remains Arrow-native and reuses source buffers.
    fit_rows = min(len(binary_table), args.fit_rows)
    frame = binary_table.slice(0, fit_rows).to_pandas(
        split_blocks=True,
        self_destruct=False,
    )
    y_fit = y[:fit_rows]

    t0 = time.perf_counter()
    full = _build_full_graph(frame, args.seed)
    full_fit_seconds = time.perf_counter() - t0
    full_kernel = full.benchmark_kernel_arrow(
        table,
        target_rows=args.target_rows,
        target_columns=args.columns,
        probe_rows=args.probe_rows,
        execute_if_estimated_under=args.execute_if_estimated_under,
    )

    t0 = time.perf_counter()
    selected, auc = _build_selected_graph(frame, y_fit, args.seed)
    selected_fit_seconds = time.perf_counter() - t0
    selected_kernel = selected.benchmark_kernel_arrow(
        table,
        target_rows=args.target_rows,
        target_columns=args.columns,
        probe_rows=args.probe_rows,
        execute_if_estimated_under=args.execute_if_estimated_under,
    )
    selected_materialized = selected.benchmark_scale_arrow(
        table,
        target_rows=args.target_rows,
        target_columns=args.columns,
        probe_rows=args.probe_rows,
        execute_if_estimated_under=args.execute_if_estimated_under,
    )

    return {
        "environment": {
            "ace_feature_eng_version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "source": {
            **source,
            "binary_classes": binary_classes,
            "binary_rows_in_replay_block": int(mask.sum()),
            "fit_rows": fit_rows,
        },
        "target": {
            "rows": args.target_rows,
            "columns": args.columns,
            "cells": args.target_rows * args.columns,
            "theoretical_float64_input_bytes": args.target_rows * args.columns * 8,
            "materialized": False,
        },
        "full_graph": {
            "fit_seconds": full_fit_seconds,
            "generated_features": len(full.generated_feature_names_),
            "feature_families": sorted(
                set(full.feature_plan().get("family", pd.Series(dtype=str)).astype(str))
            ),
            "kernel": full_kernel,
        },
        "selected_graph": {
            "fit_seconds": selected_fit_seconds,
            "auc": auc,
            "generated_features": len(selected.generated_feature_names_),
            "kernel": selected_kernel,
            "materialized": selected_materialized,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", type=int, required=True)
    parser.add_argument("--columns", type=int, default=500)
    parser.add_argument("--physical-rows", type=int, default=32768)
    parser.add_argument("--fit-rows", type=int, default=12000)
    parser.add_argument("--target-rows", type=int, default=1_000_000_000)
    parser.add_argument("--probe-rows", type=int, default=1_000_000)
    parser.add_argument("--execute-if-estimated-under", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = benchmark_dataset(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")

    summary = {
        "dataset_id": args.dataset_id,
        "name": result["source"]["name"],
        "source_shape": [
            result["source"]["source_rows"],
            result["source"]["source_columns"],
        ],
        "cardinality_median": result["source"]["cardinality_median"],
        "cardinality_p90": result["source"]["cardinality_p90"],
        "full_generated": result["full_graph"]["generated_features"],
        "full_kernel_estimated_seconds": result["full_graph"]["kernel"]["estimated_target_seconds"],
        "full_kernel_derived_values_per_second": result["full_graph"]["kernel"]["derived_values_per_second"],
        "selected_auc": result["selected_graph"]["auc"],
        "selected_generated": result["selected_graph"]["generated_features"],
        "selected_kernel_estimated_seconds": result["selected_graph"]["kernel"]["estimated_target_seconds"],
        "selected_materialized_estimated_seconds": result["selected_graph"]["materialized"]["estimated_target_seconds"],
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
