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
import csv
import json
import platform
import time
from collections import Counter
from pathlib import Path
from typing import Any

import fsspec
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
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
    1038: "gina_agnostic",
    41161: "riccardo",
    41165: "robert",
}


def _openml_metadata(dataset_id: int) -> dict[str, Any]:
    response = requests.get(
        f"https://www.openml.org/api/v1/json/data/{int(dataset_id)}",
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    description = payload.get("data_set_description", {})
    if not description:
        raise RuntimeError(
            f"OpenML {dataset_id} returned no data_set_description"
        )
    target = description.get("default_target_attribute")
    if not target:
        raise RuntimeError(
            f"OpenML {dataset_id} metadata lacks a default target"
        )
    if not description.get("parquet_url") and not description.get("url"):
        raise RuntimeError(
            f"OpenML {dataset_id} metadata exposes neither parquet_url nor data url"
        )
    return description


def _openml_feature_metadata(dataset_id: int) -> list[dict[str, Any]]:
    response = requests.get(
        f"https://www.openml.org/api/v1/json/data/features/{int(dataset_id)}",
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    features = payload.get("data_features", {}).get("feature", [])
    if isinstance(features, dict):
        features = [features]
    return [dict(feature) for feature in features]


def _arff_numeric_value(token: str) -> float:
    value = token.strip().strip("'\"")
    if value in {"", "?"}:
        return float("nan")
    return float(value)


def _read_arff_projected_replay_block(
    dataset_id: int,
    metadata: dict[str, Any],
    columns: int,
    physical_rows: int,
) -> tuple[pa.Table, np.ndarray, dict[str, Any]]:
    """Stream a bounded projected ARFF block without materializing the source.

    This is the row-format fallback for OpenML datasets whose advertised
    parquet_url is absent or not actually Parquet. Feature metadata chooses the
    highest-cardinality numeric inputs before any data row is read.
    """
    target = str(metadata["default_target_attribute"])
    features = _openml_feature_metadata(dataset_id)
    if not features:
        raise RuntimeError(f"OpenML {dataset_id} exposes no feature metadata")

    target_names = {part.strip() for part in target.split(",") if part.strip()}
    numeric: list[tuple[int, str, int]] = []
    target_index: int | None = None
    target_name: str | None = None
    for feature in features:
        name = str(feature.get("name", ""))
        try:
            index = int(feature.get("index"))
        except (TypeError, ValueError):
            continue
        is_target = str(feature.get("is_target", "")).lower() == "true" or name in target_names
        if is_target:
            if target_index is None:
                target_index = index
                target_name = name
            continue
        data_type = str(feature.get("data_type", "")).lower()
        if data_type not in {"numeric", "real", "integer"}:
            continue
        try:
            distinct = int(float(feature.get("number_of_distinct_values") or 0))
        except (TypeError, ValueError):
            distinct = 0
        numeric.append((index, name, distinct))

    if target_index is None:
        raise RuntimeError(f"OpenML {dataset_id} target {target!r} not found in feature metadata")
    if len(numeric) < columns:
        raise RuntimeError(
            f"OpenML {dataset_id} has only {len(numeric)} numeric ARFF inputs; "
            f"{columns} required"
        )

    numeric.sort(key=lambda item: (-item[2], item[0]))
    selected_meta = numeric[:columns]
    selected_indices = [item[0] for item in selected_meta]
    selected_names = [item[1] for item in selected_meta]
    selected_cardinality = [item[2] for item in selected_meta]
    selected_position = {source: position for position, source in enumerate(selected_indices)}

    data_url = str(metadata.get("url") or "")
    if not data_url:
        raise RuntimeError(
            f"OpenML {dataset_id} needs ARFF fallback but metadata has no data url"
        )

    matrix = np.empty((physical_rows, columns), dtype=np.float64)
    targets: list[str] = []
    rows = 0
    response = requests.get(data_url, stream=True, timeout=(30, 300))
    response.raise_for_status()
    response.raw.decode_content = True
    in_data = False
    for raw_line in response.iter_lines(decode_unicode=True):
        if raw_line is None:
            continue
        line = str(raw_line).strip()
        if not line or line.startswith("%"):
            continue
        if not in_data:
            if line.lower().startswith("@data"):
                in_data = True
            continue
        if rows >= physical_rows:
            break

        if line.startswith("{") and line.endswith("}"):
            matrix[rows].fill(0.0)
            target_value: str | None = None
            body = line[1:-1].strip()
            if body:
                for item in next(csv.reader([body], skipinitialspace=True)):
                    parts = item.strip().split(None, 1)
                    if len(parts) != 2:
                        continue
                    source_index = int(parts[0])
                    token = parts[1]
                    output_index = selected_position.get(source_index)
                    if output_index is not None:
                        matrix[rows, output_index] = _arff_numeric_value(token)
                    if source_index == target_index:
                        target_value = token.strip().strip("'\"")
            if target_value is None:
                raise RuntimeError(
                    f"OpenML {dataset_id} sparse ARFF row omitted target {target_name!r}"
                )
            targets.append(target_value)
        else:
            values = next(csv.reader([line], skipinitialspace=True))
            if target_index >= len(values):
                raise RuntimeError(
                    f"OpenML {dataset_id} ARFF row has {len(values)} values; "
                    f"target index is {target_index}"
                )
            for output_index, source_index in enumerate(selected_indices):
                matrix[rows, output_index] = _arff_numeric_value(values[source_index])
            targets.append(values[target_index].strip().strip("'\""))
        rows += 1

    if rows == 0:
        raise RuntimeError(f"OpenML {dataset_id} ARFF stream produced no data rows")

    matrix = np.ascontiguousarray(matrix[:rows])
    table = pa.Table.from_arrays(
        [pa.array(matrix[:, index], from_pandas=True) for index in range(columns)],
        names=selected_names,
    )
    finite_cardinality = [value for value in selected_cardinality if value > 0]
    source = {
        "dataset_id": dataset_id,
        "name": str(metadata.get("name", DEFAULT_DATASETS.get(dataset_id, dataset_id))),
        "parquet_url": metadata.get("parquet_url"),
        "data_url": data_url,
        "source_rows": int(float(metadata.get("NumberOfInstances") or rows)),
        "source_columns": len(features) - 1,
        "replay_rows": rows,
        "projected_columns": columns,
        "cardinality_sample_rows": rows,
        "cardinality_profile_columns": len(numeric),
        "high_cardinality_selection": True,
        "cardinality_min": min(finite_cardinality) if finite_cardinality else 0,
        "cardinality_median": float(np.median(finite_cardinality)) if finite_cardinality else 0.0,
        "cardinality_p90": float(np.quantile(finite_cardinality, 0.90)) if finite_cardinality else 0.0,
        "cardinality_max": max(finite_cardinality) if finite_cardinality else 0,
        "source_mode": "openml-arff-stream-projection",
        "selected_columns": selected_names,
    }
    return table, np.asarray(targets, dtype=object), source


def _numeric_feature_names(schema: pa.Schema, target: str) -> list[str]:
    """Resolve numeric inputs from Arrow schema only.

    Accessing OpenML dataset.features can trigger a data download in current
    clients. The billion-scale loader therefore treats Parquet/Arrow metadata
    as the sole source of physical typing.
    """
    target_names = {part.strip() for part in str(target).split(",") if part.strip()}
    names: list[str] = []
    for field in schema:
        if field.name in target_names:
            continue
        dtype = field.type
        if (
            pa.types.is_integer(dtype)
            or pa.types.is_floating(dtype)
            or pa.types.is_decimal(dtype)
        ):
            names.append(field.name)
    return names


def _read_projected_replay_block(
    dataset_id: int,
    columns: int,
    physical_rows: int,
    cardinality_profile_rows: int,
    cardinality_profile_columns: int,
) -> tuple[pa.Table, np.ndarray, dict[str, Any]]:
    metadata = _openml_metadata(dataset_id)
    target = str(metadata["default_target_attribute"])
    url = str(metadata.get("parquet_url") or "")
    if not url:
        return _read_arff_projected_replay_block(
            dataset_id,
            metadata,
            columns,
            physical_rows,
        )

    # HTTPFile implements seek/range reads. Parquet projection means only the
    # footer plus selected column chunks are fetched; the complete source is
    # never copied to local disk or RAM.
    with fsspec.open(
        url,
        mode="rb",
        block_size=8 * 1024 * 1024,
        cache_type="readahead",
    ) as handle:
        magic = handle.read(4)
        handle.seek(0)
        if magic != b"PAR1":
            return _read_arff_projected_replay_block(
                dataset_id,
                metadata,
                columns,
                physical_rows,
            )
        try:
            parquet = pq.ParquetFile(handle)
        except (pa.ArrowInvalid, OSError):
            return _read_arff_projected_replay_block(
                dataset_id,
                metadata,
                columns,
                physical_rows,
            )
        arrow_schema = parquet.schema_arrow
        schema_names = arrow_schema.names
        numeric = _numeric_feature_names(arrow_schema, target)
        if len(numeric) < columns:
            raise RuntimeError(
                f"OpenML {dataset_id} has only {len(numeric)} usable input columns; "
                f"{columns} required"
            )

        # Profile a bounded real slice and deliberately select the highest-
        # cardinality 500 variables. This makes "high cardinality" a measured
        # benchmark condition instead of an assumption about column order.
        profile_width = min(
            len(numeric),
            max(columns, int(cardinality_profile_columns)),
        )
        profile_names = numeric[:profile_width]
        profile_iterator = parquet.iter_batches(
            batch_size=max(256, int(cardinality_profile_rows)),
            columns=profile_names,
            use_threads=True,
        )
        try:
            profile_batch = next(profile_iterator)
        except StopIteration as exc:
            raise RuntimeError(
                f"OpenML {dataset_id} produced no rows for cardinality profiling"
            ) from exc
        profile_batch = profile_batch.slice(
            0,
            min(len(profile_batch), max(1, int(cardinality_profile_rows))),
        )
        profile_cardinality = {
            name: int(
                pc.count_distinct(profile_batch.column(index)).as_py() or 0
            )
            for index, name in enumerate(profile_names)
        }
        profile_order = {name: index for index, name in enumerate(profile_names)}
        selected = sorted(
            profile_names,
            key=lambda name: (
                -profile_cardinality[name],
                profile_order[name],
            ),
        )[:columns]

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
            profile_cardinality.get(
                name,
                int(pc.count_distinct(cardinality_sample.column(index)).as_py() or 0),
            )
            for index, name in enumerate(selected)
        ]
        finite_cardinality = [value for value in cardinalities if value > 0]
        source_rows = int(parquet.metadata.num_rows)
        source_columns = len(schema_names) - 1

    source = {
        "dataset_id": dataset_id,
        "name": str(metadata.get("name", DEFAULT_DATASETS.get(dataset_id, dataset_id))),
        "parquet_url": url,
        "source_rows": source_rows,
        "source_columns": source_columns,
        "replay_rows": rows,
        "projected_columns": len(selected),
        "cardinality_sample_rows": len(profile_batch),
        "cardinality_profile_columns": len(profile_names),
        "high_cardinality_selection": True,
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
        args.cardinality_profile_rows,
        args.cardinality_profile_columns,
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
    full_kernel = full.benchmark_candidate_kernel_arrow(
        table,
        target_rows=args.target_rows,
        target_columns=args.columns,
        probe_rows=args.probe_rows,
        execute_if_estimated_under=args.execute_if_estimated_under,
    )
    virtual_plan = full.virtual_feature_graph(
        target_rows=args.target_rows,
        candidate_graph=True,
    )
    virtual_kernel = full.benchmark_virtual_candidate_kernel_arrow(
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
            "selected_generated_features": len(full.generated_feature_names_),
            "generated_features": len(full.candidate_generated_feature_names_),
            "feature_families": sorted(
                {
                    str(spec.get("family", ""))
                    for spec in full.candidate_feature_specs_
                }
            ),
            "kernel": full_kernel,
            "virtual_plan": virtual_plan,
            "virtual_kernel": virtual_kernel,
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
    parser.add_argument("--cardinality-profile-rows", type=int, default=2048)
    parser.add_argument("--cardinality-profile-columns", type=int, default=1024)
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
        "full_kernel_active_derived_values_per_second": result["full_graph"]["kernel"].get("active_derived_values_per_second"),
        "full_kernel_strategy": result["full_graph"]["kernel"].get("best_strategy"),
        "virtualized_fraction": result["full_graph"]["virtual_plan"]["virtualized_fraction"],
        "virtualized_features": result["full_graph"]["virtual_plan"]["virtualized_features"],
        "virtual_physical_features": result["full_graph"]["virtual_plan"]["physical_discovery_features"],
        "virtual_kernel_estimated_seconds": result["full_graph"]["virtual_kernel"]["estimated_target_seconds"],
        "full_active_generated": result["full_graph"]["kernel"].get("active_generated_features"),
        "full_constant_folded": result["full_graph"]["kernel"].get("constant_folded_features"),
        "selected_auc": result["selected_graph"]["auc"],
        "selected_generated": result["selected_graph"]["generated_features"],
        "selected_kernel_estimated_seconds": result["selected_graph"]["kernel"]["estimated_target_seconds"],
        "selected_materialized_estimated_seconds": result["selected_graph"]["materialized"]["estimated_target_seconds"],
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
