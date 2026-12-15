"""Measured distributed full-candidate-graph shard benchmark.

This is the execution primitive used by the adaptive PageRank-style scale gate.
It reads only a bounded projected OpenML replay block, fits the complete
candidate graph, and then executes the requested logical row shard in Rust.
The logical billion-row dataset is never materialized.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openml_billion_suite import (
    _build_full_graph,
    _read_projected_replay_block,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", type=int, default=1038)
    parser.add_argument("--columns", type=int, default=500)
    parser.add_argument("--physical-rows", type=int, default=32768)
    parser.add_argument("--cardinality-profile-rows", type=int, default=2048)
    parser.add_argument("--cardinality-profile-columns", type=int, default=4096)
    parser.add_argument("--fit-rows", type=int, default=12000)
    parser.add_argument("--target-rows", type=int, required=True)
    parser.add_argument("--probe-rows", type=int, default=1_000_000)
    parser.add_argument("--execute-if-estimated-under", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    table, _, source = _read_projected_replay_block(
        args.dataset_id,
        args.columns,
        args.physical_rows,
        args.cardinality_profile_rows,
        args.cardinality_profile_columns,
    )
    fit_rows = min(len(table), args.fit_rows)
    frame = table.slice(0, fit_rows).to_pandas(
        split_blocks=True,
        self_destruct=False,
    )
    engineer = _build_full_graph(frame, args.seed)
    result = engineer.benchmark_candidate_kernel_arrow(
        table,
        target_rows=args.target_rows,
        target_columns=args.columns,
        probe_rows=min(args.probe_rows, max(args.target_rows, 1)),
        execute_if_estimated_under=args.execute_if_estimated_under,
    )
    payload = {
        "dataset_id": args.dataset_id,
        "source": source,
        "target_rows": args.target_rows,
        "target_columns": args.columns,
        "generated_features": len(engineer.candidate_generated_feature_names_),
        "kernel": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "dataset_id": args.dataset_id,
        "target_rows": args.target_rows,
        "generated_features": payload["generated_features"],
        "best_strategy": result.get("best_strategy"),
        "estimated_seconds": result["estimated_target_seconds"],
        "measured_seconds": result.get("measured_target_seconds"),
        "derived_values_per_second": result["derived_values_per_second"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
