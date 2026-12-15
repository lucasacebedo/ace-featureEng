"""Billion-scale feature-generation calibration and autoresearch ratchet.

This benchmark NEVER allocates the target matrix. It measures bounded, zero-copy
native kernels on progressively larger samples, fits a throughput model, and
projects the cost of 1B x 500 plus the 50M-clients x 24-month banking case.

Quality is intentionally gated elsewhere on real OpenML datasets; this file is
a systems benchmark, not a predictive-quality benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
from arro3.core import Array as ArrowArray
from arro3.core import Table as ArrowTable

from ace_feature_eng import __version__

try:
    from ace_feature_eng import _native
except ImportError as exc:  # pragma: no cover - benchmark environment
    raise SystemExit("Native ace-featureEng wheel is required") from exc


def _matrix(rows: int, cols: int, seed: int) -> np.ndarray:
    """Create one bounded calibration matrix; the target scale is never materialized."""
    rng = np.random.default_rng(seed)
    matrix = np.empty((rows, cols), dtype=np.float64, order="C")
    base = rng.standard_normal(rows)
    for column in range(cols):
        # Mix smooth, sparse and nonlinear-looking columns without allocating
        # any second rows x cols matrix.
        scale = 1.0 + (column % 17) / 17.0
        if column % 7 == 0:
            matrix[:, column] = np.where(base > 0.8, base * scale, 0.0)
        elif column % 5 == 0:
            matrix[:, column] = np.sin(base * (1.0 + column % 11)) * scale
        else:
            matrix[:, column] = base * scale + (column % 13) * 0.01
    return matrix


def _recipe(feature_count: int, cols: int) -> list[dict]:
    specs = []
    operators = ("safe_ratio", "difference", "product", "mean")
    for index in range(feature_count):
        left = (index * 7) % cols
        right = (index * 13 + 1) % cols
        operator = operators[index % len(operators)]
        specs.append(
            {
                "name": f"bench_{operator}_{index}",
                "family": "billion_benchmark",
                "operator": operator,
                "inputs": [left, right],
                "depth": 2,
                "estimated_cardinality": 4096,
                "output_kind": "numeric",
                "priority": 1.0,
            }
        )
    return specs


def _compact_arrow_sample(
    matrix: np.ndarray,
    specs: list[dict],
    required_cols: list[int],
) -> tuple[ArrowTable, str, int]:
    """Build a bounded projected Arrow sample; setup is outside timed execution.

    Each source column is copied once only to turn the row-major calibration
    matrix into the columnar layout used by production Arrow sources. The
    benchmark reports these setup bytes and never extrapolates this copy to the
    target dataset.
    """
    remap = {old: new for new, old in enumerate(required_cols)}
    compact_specs = []
    arrays = {}
    setup_bytes = 0
    names = []
    for new_index, old_index in enumerate(required_cols):
        values = np.ascontiguousarray(matrix[:, old_index], dtype=np.float64)
        setup_bytes += int(values.nbytes)
        name = f"source_{new_index}"
        names.append(name)
        arrays[name] = ArrowArray.from_numpy(values)

    for spec in specs:
        compact = dict(spec)
        compact["inputs"] = [remap[int(index)] for index in spec["inputs"]]
        compact_specs.append(compact)

    table = ArrowTable.from_pydict(arrays)
    recipe = {
        "expected_names": names,
        "specs": compact_specs,
        "groups": [],
        "selected_temporal": [],
        "generated_names": [str(spec["name"]) for spec in compact_specs],
        "keep_original": False,
    }
    return (
        table,
        json.dumps(recipe, separators=(",", ":")),
        setup_bytes,
    )


def _time(fn, repeats: int) -> tuple[float, list[float]]:
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return float(statistics.median(samples)), samples


def _logical_state(
    matrix: np.ndarray,
    target_rows: int,
) -> tuple[dict, float, int]:
    """Build a target-row-equivalent ACE State by associative merges only.

    The calibration rows are intentionally reused. This measures state-merge
    complexity, not raw-data ingestion, and is labelled accordingly.
    """
    base_json = _native.sufficient_stats_cpu(matrix)
    sample_rows = len(matrix)
    if target_rows <= sample_rows:
        started = time.perf_counter()
        state = json.loads(_native.sufficient_stats_cpu(matrix[:target_rows]))
        return state, time.perf_counter() - started, target_rows

    powers: list[tuple[int, str]] = [(sample_rows, base_json)]
    while powers[-1][0] * 2 <= target_rows:
        rows, state_json = powers[-1]
        powers.append(
            (
                rows * 2,
                _native.merge_sufficient_stats(state_json, state_json),
            )
        )

    remaining = target_rows
    parts: list[str] = []
    represented_rows = 0
    started = time.perf_counter()
    for rows, state_json in reversed(powers):
        if rows <= remaining:
            parts.append(state_json)
            remaining -= rows
            represented_rows += rows

    if remaining:
        partial_json = _native.sufficient_stats_cpu(matrix[:remaining])
        parts.append(partial_json)
        represented_rows += remaining

    merged = parts[0]
    for part in parts[1:]:
        merged = _native.merge_sufficient_stats(merged, part)
    seconds = time.perf_counter() - started
    return json.loads(merged), seconds, represented_rows


def _state_rank(state: dict, specs: list[dict]) -> list[tuple[float, int]]:
    """Cheap full-population stability/cost prior from ACE State.

    Predictive evidence remains OOF on real/sampled data. This score makes
    global missingness/variance and source-I/O cost available without raw rows.
    """
    stats = state["stats"]
    ranking: list[tuple[float, int]] = []
    for index, spec in enumerate(specs):
        input_stats = [stats[int(column)] for column in spec["inputs"]]
        stability = 0.0
        for item in input_stats:
            observed = max(int(item["observed"]), 0)
            missing = max(int(item["missing"]), 0)
            total = max(observed + missing, 1)
            mean = float(item["sum"]) / max(observed, 1)
            variance = max(
                float(item["sum_sq"]) / max(observed, 1) - mean * mean,
                0.0,
            )
            stability += math.log1p(variance) - 2.0 * missing / total
        stability /= max(len(input_stats), 1)
        io_penalty = 0.025 * max(0, len(spec["inputs"]) - 1)
        ranking.append((stability - io_penalty, index))
    ranking.sort(reverse=True)
    return ranking


def _batch_transform(
    matrix: np.ndarray,
    specs_json: str,
    batch_rows: int,
) -> None:
    for start in range(0, len(matrix), batch_rows):
        batch = matrix[start : start + batch_rows]
        # Slices along axis 0 remain C-contiguous and are borrowed by PyO3.
        if not batch.flags.c_contiguous:
            raise RuntimeError("benchmark batch unexpectedly lost C contiguity")
        _native.transform_cpu(batch, specs_json)


def experiment(
    matrix: np.ndarray,
    specs_json: str,
    batch_rows: int,
    repeats: int,
) -> dict:
    seconds, runs = _time(
        lambda: _batch_transform(matrix, specs_json, batch_rows),
        repeats,
    )
    return {
        "batch_rows": int(batch_rows),
        "seconds": seconds,
        "runs": runs,
        "rows_per_second": float(len(matrix) / max(seconds, 1e-12)),
    }


def append_ratchet(path: Path, experiments: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    best = min(row["seconds"] for row in experiments)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "timestamp_unix",
                "batch_rows",
                "seconds",
                "rows_per_second",
                "kept",
            ),
            delimiter="\t",
        )
        if not existed:
            writer.writeheader()
        now = int(time.time())
        for row in experiments:
            writer.writerow(
                {
                    "timestamp_unix": now,
                    "batch_rows": row["batch_rows"],
                    "seconds": f"{row['seconds']:.9f}",
                    "rows_per_second": f"{row['rows_per_second']:.3f}",
                    "kept": int(row["seconds"] == best),
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-rows", type=int, default=1_000_000_000)
    parser.add_argument("--target-cols", type=int, default=500)
    parser.add_argument("--sample-rows", type=int, default=16_384)
    parser.add_argument("--sample-cols", type=int, default=500)
    parser.add_argument("--features", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-sample-mb", type=float, default=256.0)
    parser.add_argument("--target-seconds", type=float, default=10.0)
    parser.add_argument(
        "--ratchet",
        type=Path,
        default=Path("benchmarks/results/billion_autosearch.tsv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/billion_scale_latest.json"),
    )
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()

    sample_bytes = args.sample_rows * args.sample_cols * 8
    if sample_bytes > args.max_sample_mb * 1024**2:
        raise SystemExit(
            f"Calibration sample would use {sample_bytes / 1024**2:.1f} MiB, "
            f"above --max-sample-mb={args.max_sample_mb:.1f}. "
            "Reduce --sample-rows; never materialize the target matrix."
        )

    matrix = _matrix(args.sample_rows, args.sample_cols, args.seed)
    if not matrix.flags.c_contiguous:
        raise RuntimeError("calibration matrix must be C-contiguous")
    specs = _recipe(args.features, args.sample_cols)
    specs_json = json.dumps(specs, separators=(",", ":"))
    required_cols = sorted(
        {int(column) for spec in specs for column in spec["inputs"]}
    )
    arrow_table, arrow_recipe_json, arrow_setup_bytes = _compact_arrow_sample(
        matrix,
        specs,
        required_cols,
    )

    # Warm native code and allocators.
    _native.sufficient_stats_cpu(matrix[: min(512, len(matrix))])
    _native.feature_stats_cpu(matrix[: min(512, len(matrix))], specs_json)
    _native.transform_cpu(matrix[: min(512, len(matrix))], specs_json)
    _native.feature_stats_arrow(arrow_table, arrow_recipe_json)

    stats_seconds, stats_runs = _time(
        lambda: _native.sufficient_stats_cpu(matrix),
        args.repeats,
    )
    scan_cells_per_second = (
        args.sample_rows * args.sample_cols / max(stats_seconds, 1e-12)
    )

    feature_state_seconds, feature_state_runs = _time(
        lambda: _native.feature_stats_cpu(matrix, specs_json),
        args.repeats,
    )
    feature_state_rows_per_second = (
        args.sample_rows / max(feature_state_seconds, 1e-12)
    )

    arrow_feature_state_seconds, arrow_feature_state_runs = _time(
        lambda: _native.feature_stats_arrow(arrow_table, arrow_recipe_json),
        args.repeats,
    )
    arrow_feature_state_rows_per_second = (
        args.sample_rows / max(arrow_feature_state_seconds, 1e-12)
    )
    arrow_required_cells_per_second = (
        args.sample_rows
        * len(required_cols)
        / max(arrow_feature_state_seconds, 1e-12)
    )

    logical_state, logical_merge_seconds, logical_rows = _logical_state(
        matrix,
        args.target_rows,
    )
    hot_rank_seconds, hot_rank_runs = _time(
        lambda: _state_rank(logical_state, specs),
        max(25, args.repeats),
    )

    candidates = sorted(
        {
            min(args.sample_rows, value)
            for value in (512, 2048, 8192, 32768, 131072, args.sample_rows)
            if value > 0
        }
    )
    experiments = [
        experiment(matrix, specs_json, batch_rows, args.repeats)
        for batch_rows in candidates
    ]
    best = min(experiments, key=lambda row: row["seconds"])
    append_ratchet(args.ratchet, experiments)

    target_input_cells = args.target_rows * args.target_cols
    target_input_bytes = target_input_cells * 8
    projected_full_scan_seconds = (
        target_input_cells / max(scan_cells_per_second, 1e-12)
    )

    required_fraction = len(required_cols) / max(args.sample_cols, 1)
    projected_required_input_cells = args.target_rows * len(required_cols)
    projected_required_scan_seconds = (
        projected_required_input_cells / max(scan_cells_per_second, 1e-12)
    )

    transform_rows_per_second = best["rows_per_second"]
    projected_transform_seconds = (
        args.target_rows / max(transform_rows_per_second, 1e-12)
    )
    projected_pipeline_seconds = (
        projected_required_scan_seconds + projected_transform_seconds
    )
    projected_feature_state_seconds = (
        args.target_rows / max(feature_state_rows_per_second, 1e-12)
    )
    projected_arrow_feature_state_seconds = (
        args.target_rows / max(arrow_feature_state_rows_per_second, 1e-12)
    )

    bank_customers = 50_000_000
    bank_months = 24
    bank_rows = bank_customers * bank_months
    bank_projected_seconds = projected_pipeline_seconds * (
        bank_rows / args.target_rows
    )
    incremental_month_seconds = projected_pipeline_seconds * (
        bank_customers / args.target_rows
    )
    incremental_month_state_seconds = projected_feature_state_seconds * (
        bank_customers / args.target_rows
    )
    incremental_month_arrow_state_seconds = (
        projected_arrow_feature_state_seconds
        * bank_customers
        / args.target_rows
    )

    target_workers_cold = max(
        1,
        math.ceil(projected_full_scan_seconds / max(args.target_seconds, 1e-12)),
    )
    target_workers_selected = max(
        1,
        math.ceil(projected_pipeline_seconds / max(args.target_seconds, 1e-12)),
    )
    target_workers_bank_backfill = max(
        1,
        math.ceil(bank_projected_seconds / max(args.target_seconds, 1e-12)),
    )
    target_workers_feature_state = max(
        1,
        math.ceil(projected_feature_state_seconds / max(args.target_seconds, 1e-12)),
    )
    target_workers_arrow_feature_state = max(
        1,
        math.ceil(
            projected_arrow_feature_state_seconds
            / max(args.target_seconds, 1e-12)
        ),
    )

    required_bandwidth_full_gbps = (
        target_input_bytes / max(args.target_seconds, 1e-12) / 1e9
    )
    projected_required_bytes = args.target_rows * len(required_cols) * 8
    required_bandwidth_projected_gbps = (
        projected_required_bytes / max(args.target_seconds, 1e-12) / 1e9
    )
    materialized_output_bytes = args.target_rows * args.features * 8
    required_output_bandwidth_gbps = (
        materialized_output_bytes / max(args.target_seconds, 1e-12) / 1e9
    )

    result = {
        "environment": {
            "ace_feature_eng_version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
        },
        "contract": {
            "target_rows": args.target_rows,
            "target_cols": args.target_cols,
            "target_cells": target_input_cells,
            "target_raw_float64_bytes": target_input_bytes,
            "target_seconds": args.target_seconds,
            "target_materialized": False,
            "calibration_only": True,
            "quality_source": "OpenML real-data benchmark, not this systems calibration",
        },
        "sample": {
            "rows": args.sample_rows,
            "cols": args.sample_cols,
            "bytes": sample_bytes,
            "features_generated": args.features,
            "required_source_columns": len(required_cols),
            "required_source_fraction": required_fraction,
            "zero_copy_numpy_input": True,
            "arrow_columnar_setup_bytes_bounded_not_extrapolated": arrow_setup_bytes,
        },
        "sufficient_statistics": {
            "median_seconds": stats_seconds,
            "runs": stats_runs,
            "cells_per_second": scan_cells_per_second,
            "projected_full_1b_x_500_seconds": projected_full_scan_seconds,
        },
        "feature_state": {
            "row_major": {
                "median_seconds": feature_state_seconds,
                "runs": feature_state_runs,
                "rows_per_second": feature_state_rows_per_second,
                "projected_1b_rows_seconds": projected_feature_state_seconds,
            },
            "arrow_projected_columnar": {
                "median_seconds": arrow_feature_state_seconds,
                "runs": arrow_feature_state_runs,
                "rows_per_second": arrow_feature_state_rows_per_second,
                "required_source_cells_per_second": arrow_required_cells_per_second,
                "projected_1b_rows_seconds": projected_arrow_feature_state_seconds,
                "source_columns": len(required_cols),
                "zero_copy_processing": True,
            },
            "materializes_feature_values": False,
        },
        "hot_state": {
            "logical_rows": logical_rows,
            "merge_seconds": logical_merge_seconds,
            "rank_seconds": hot_rank_seconds,
            "rank_runs": hot_rank_runs,
            "raw_rows_touched_during_rank": 0,
            "note": (
                "Logical target state is built from associative merges of bounded "
                "calibration states; this measures hot-state complexity, not ingestion."
            ),
        },
        "autosearch": {
            "experiments": experiments,
            "best_batch_rows": best["batch_rows"],
            "best_seconds": best["seconds"],
            "best_rows_per_second": transform_rows_per_second,
            "ratchet_file": str(args.ratchet),
        },
        "projection_pushdown": {
            "required_columns": required_cols,
            "projected_required_scan_seconds": projected_required_scan_seconds,
            "projected_transform_seconds": projected_transform_seconds,
            "projected_pipeline_seconds": projected_pipeline_seconds,
        },
        "bank_case": {
            "customers": bank_customers,
            "months": bank_months,
            "logical_rows": bank_rows,
            "source_columns": args.target_cols,
            "projected_24_month_backfill_seconds_single_worker": bank_projected_seconds,
            "projected_one_new_month_seconds_single_worker": incremental_month_seconds,
            "projected_one_new_month_feature_state_seconds_single_worker": incremental_month_state_seconds,
            "projected_one_new_month_arrow_feature_state_seconds_single_worker": incremental_month_arrow_state_seconds,
        },
        "distributed_target": {
            "target_seconds": args.target_seconds,
            "runner_equivalent_workers_for_cold_1b_x_500": target_workers_cold,
            "runner_equivalent_workers_for_selected_1b_pipeline": target_workers_selected,
            "runner_equivalent_workers_for_1b_feature_state": target_workers_feature_state,
            "runner_equivalent_workers_for_1b_arrow_feature_state": target_workers_arrow_feature_state,
            "runner_equivalent_workers_for_bank_24_month_backfill": target_workers_bank_backfill,
            "idealized": True,
            "note": (
                "Worker counts are throughput ratios, not measured cluster speedups; "
                "production validation must include storage/network contention."
            ),
        },
        "physics": {
            "full_scan_required_bandwidth_gb_s_for_target": required_bandwidth_full_gbps,
            "projected_columns_required_bandwidth_gb_s_for_target": required_bandwidth_projected_gbps,
            "materialized_output_bytes": materialized_output_bytes,
            "materialized_output_required_bandwidth_gb_s_for_target": required_output_bandwidth_gbps,
            "note": (
                "A cold exact scan cannot beat storage/memory bandwidth. "
                "Sub-second/seconds discovery requires projection, sampling/sketches, "
                "incremental sufficient-state maintenance, or distributed aggregate bandwidth."
            ),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"RESULT={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
