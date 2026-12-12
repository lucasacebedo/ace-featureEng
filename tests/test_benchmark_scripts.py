from __future__ import annotations

import ast
from pathlib import Path


def test_benchmark_scripts_parse() -> None:
    root = Path(__file__).resolve().parents[1]
    paths = [
        root / "benchmarks" / "three_way_risk_benchmark.py",
        root / "benchmarks" / "generic_150_predictive_benchmark.py",
        root / "benchmarks" / "ace_ablation_benchmark.py",
        root / "benchmarks" / "risk_suite.py",
        root / "benchmarks" / "risk_model_quality.py",
    ]
    for path in paths:
        ast.parse(path.read_text(), filename=str(path))
