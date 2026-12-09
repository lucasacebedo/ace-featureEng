"""Run ace libraries across BeyondArena-Lite (one split per dataset)."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from tabarena.benchmark.experiment import BeyondArenaExperimentBundle
from tabarena.contexts import BeyondArenaContext

from beyondarena_ace_model import AceRobustnessModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument(
        "--subset",
        action="append",
        default=None,
        help="BeyondArena subset predicate; repeat to AND predicates. Default: lite",
    )
    return parser.parse_args()


def summarize(log_path: Path, output_path: Path) -> int:
    records = []
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))

    fit_records = [r for r in records if r.get("phase") == "fit"]
    status_counts = Counter(r.get("status", "unknown") for r in fit_records)
    errors = [
        {
            "model_path": r.get("model_path"),
            "problem_type": r.get("problem_type"),
            "rows": r.get("rows"),
            "raw_features": r.get("raw_features"),
            "error_type": r.get("error_type"),
            "error": r.get("error"),
        }
        for r in fit_records
        if r.get("status") == "error"
    ]
    summary = {
        "fit_attempts": len(fit_records),
        "fit_ok": int(status_counts.get("ok", 0)),
        "fit_errors": int(status_counts.get("error", 0)),
        "predict_transform_errors": sum(
            1
            for r in records
            if r.get("phase") == "predict_transform" and r.get("status") == "error"
        ),
        "errors": errors,
    }
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["fit_errors"] == 0 and summary["predict_transform_errors"] == 0 else 2


def main() -> int:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.results_dir / "beyondarena_smoke.jsonl"
    summary_path = args.results_dir / "summary.json"
    os.environ["ACE_ARENA_LOG"] = str(log_path)
    if log_path.exists():
        log_path.unlink()

    subset = args.subset or ["lite"]
    experiments = BeyondArenaExperimentBundle(
        models=[(AceRobustnessModel.config_generator(), 0)],
    ).build_experiments()

    # methods=[] avoids downloading leaderboard artifacts: this run is about
    # robustness and timings of the ace libraries, not Arena ranking.
    context = BeyondArenaContext(methods=[], backend="native")
    runner_error = None
    try:
        context.build_and_run_jobs(
            experiments,
            expname=str(args.results_dir / "tabarena_run"),
            subset=subset,
            new_result_prefix="[ace] ",
            debug_mode=True,
        )
    except Exception as exc:
        runner_error = {
            "phase": "runner",
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(runner_error) + "\n")

    exit_code = summarize(log_path, summary_path)
    if runner_error is not None:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["runner_error"] = runner_error
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("RUNNER_ERROR=" + json.dumps(runner_error))
        return 2
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
