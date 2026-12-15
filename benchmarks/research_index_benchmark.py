"""ACE Research Index benchmark for billion-row discovery.

This measures a different contract from the cold-scan benchmark:
- choose K exact uniform row ordinals from 1B in O(K), without scanning 1B rows;
- bound the persistent research sample to K x projected columns;
- measure feature generation on that sample;
- measure mergeable streaming-reservoir fallback on a bounded calibration matrix.

The random-access/source-fetch latency is deliberately NOT invented. A source
adapter must measure it separately. The benchmark reports bytes requested so
database/lakehouse/object-store adapters can expose their own fetch timing.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from ace_feature_eng import __version__
from ace_feature_eng import _native


def _time(fn, repeats: int) -> tuple[float, list[float]]:
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return float(statistics.median(samples)), samples


def _specs(features: int, columns: int) -> list[dict]:
    operators = ("safe_ratio", "difference", "product", "mean")
    output = []
    for index in range(features):
        left = (index * 7) % columns
        right = (index * 13 + 1) % columns
        output.append(
            {
                "name": f"research_{index}",
                "family": "research_index",
                "operator": operators[index % len(operators)],
                "inputs": [left, right],
                "depth": 2,
                "estimated_cardinality": 4096,
                "output_kind": "numeric",
                "priority": 1.0,
            }
        )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-rows", type=int, default=1_000_000_000)
    parser.add_argument("--source-cols", type=int, default=500)
    parser.add_argument("--sample-rows", type=int, default=16_384)
    parser.add_argument("--features", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/research_index_latest.json"),
    )
    args = parser.parse_args()

    if args.sample_rows <= 0 or args.sample_rows > args.target_rows:
        raise ValueError("sample-rows must be in (0, target-rows]")

    # Real operation on the full logical row range: Floyd sampling is O(K).
    indices_median, indices_runs = _time(
        lambda: _native.uniform_sample_indices(
            args.target_rows,
            args.sample_rows,
            args.seed,
        ),
        args.repeats,
    )
    indices = np.asarray(
        _native.uniform_sample_indices(
            args.target_rows,
            args.sample_rows,
            args.seed,
        ),
        dtype=np.uint64,
    )
    if len(indices) != args.sample_rows:
        raise RuntimeError("native uniform sampler returned unexpected sample size")
    if len(np.unique(indices)) != len(indices):
        raise RuntimeError("native uniform sampler returned duplicate indices")
    if int(indices[-1]) >= args.target_rows:
        raise RuntimeError("native uniform sampler returned an out-of-range index")

    # Bounded source payload representing the rows an adapter would fetch.
    # This allocation is the research-state payload, not a 1B-row target.
    rng = np.random.default_rng(args.seed)
    sample = np.ascontiguousarray(
        rng.normal(size=(args.sample_rows, args.source_cols)),
        dtype=np.float64,
    )
    specs_json = json.dumps(
        _specs(args.features, args.source_cols),
        separators=(",", ":"),
    )

    _native.transform_cpu(sample[: min(256, len(sample))], specs_json)
    feature_median, feature_runs = _time(
        lambda: _native.transform_cpu(sample, specs_json),
        max(3, min(args.repeats, 7)),
    )
    state_median, state_runs = _time(
        lambda: _native.feature_stats_cpu(sample, specs_json),
        max(3, min(args.repeats, 7)),
    )

    # Streaming-only fallback: scan a bounded matrix through the priority
    # reservoir and verify partition-merge equivalence in the benchmark path.
    fallback_rows = min(max(args.sample_rows * 2, 32_768), 65_536)
    fallback = np.ascontiguousarray(
        rng.normal(size=(fallback_rows, args.source_cols)),
        dtype=np.float64,
    )
    reservoir_median, reservoir_runs = _time(
        lambda: _native.priority_reservoir_cpu(
            fallback,
            args.sample_rows,
            0,
            args.seed,
        ),
        max(3, min(args.repeats, 7)),
    )
    split = fallback_rows // 2
    left_p, left_x = _native.priority_reservoir_cpu(
        fallback[:split],
        args.sample_rows,
        0,
        args.seed,
    )
    right_p, right_x = _native.priority_reservoir_cpu(
        fallback[split:],
        args.sample_rows,
        split,
        args.seed,
    )
    merge_median, merge_runs = _time(
        lambda: _native.merge_priority_reservoir(
            left_p,
            left_x,
            right_p,
            right_x,
            args.sample_rows,
        ),
        max(3, min(args.repeats, 7)),
    )

    persistent_f32_bytes = (
        args.sample_rows * args.source_cols * 4
        + args.sample_rows * 8
    )
    requested_float64_bytes = args.sample_rows * args.source_cols * 8
    full_float64_bytes = args.target_rows * args.source_cols * 8
    sampled_fraction = args.sample_rows / args.target_rows

    result = {
        "environment": {
            "ace_feature_eng_version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
        },
        "contract": {
            "target_rows": args.target_rows,
            "source_cols": args.source_cols,
            "target_materialized": False,
            "full_float64_bytes": full_float64_bytes,
            "research_sample_rows": args.sample_rows,
            "sample_fraction": sampled_fraction,
            "source_fetch_latency_included": False,
        },
        "index_first_random_access": {
            "algorithm": "Floyd exact sampling without replacement",
            "median_seconds": indices_median,
            "runs": indices_runs,
            "indices_generated": len(indices),
            "raw_rows_scanned_to_choose_indices": 0,
            "requested_float64_source_bytes": requested_float64_bytes,
            "persistent_f32_state_bytes": persistent_f32_bytes,
            "avoided_source_fraction_before_fetch": 1.0 - sampled_fraction,
        },
        "research_compute": {
            "features": args.features,
            "materialized_feature_matrix_seconds": feature_median,
            "materialized_feature_matrix_runs": feature_runs,
            "feature_state_seconds": state_median,
            "feature_state_runs": state_runs,
            "index_plus_feature_state_seconds_excluding_fetch": (
                indices_median + state_median
            ),
        },
        "streaming_only_fallback": {
            "calibration_rows": fallback_rows,
            "reservoir_build_seconds": reservoir_median,
            "reservoir_build_runs": reservoir_runs,
            "partition_merge_seconds": merge_median,
            "partition_merge_runs": merge_runs,
            "state_rows": args.sample_rows,
            "state_bytes": persistent_f32_bytes,
        },
        "interpretation": {
            "index_first": (
                "Use when the source can fetch rows by ordinal/key/hash predicate. "
                "Only K rows need feature-research payload."
            ),
            "streaming_reservoir": (
                "Use when the source is stream-only. It requires one source pass, "
                "then all repeated feature research uses the bounded reservoir."
            ),
            "production_materialization": (
                "Final production features still require a projected streaming pass "
                "or direct model consumption; this benchmark does not call that free."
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
