from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ace_feature_eng import AceFeatureEngineer


def data(rows: int, months: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = rng.gamma(2.0, 500.0, rows)
    frame: dict[str, np.ndarray] = {}
    for month in range(1, months + 1):
        frame[f"balance_m{month}"] = (
            base + (months - month) * 5 + rng.normal(0, 50, rows)
        )
    frame["Current Limit"] = rng.choice([1_000.0, 2_500.0, 5_000.0], rows)
    return pd.DataFrame(frame)


def run(rows: int, months: int, backend: str, repeats: int) -> dict[str, object]:
    frame = data(rows, months)
    engine = AceFeatureEngineer(
        backend=backend,
        effort="fast",
        max_wait_seconds=None,
        keep_original=False,
        quality_filter=False,
    )

    # One untimed warm-up fit/transform prevents import/JIT/cache effects from
    # masquerading as steady-state throughput.
    engine.fit(frame)
    engine.transform(frame.head(min(rows, 10_000)))

    fit_times: list[float] = []
    transform_times: list[float] = []
    generated_features = 0
    resolved_backend = engine.backend_
    for _ in range(max(1, repeats)):
        candidate = AceFeatureEngineer(
            backend=backend,
            effort="fast",
            max_wait_seconds=None,
            keep_original=False,
            quality_filter=False,
        )
        start = time.perf_counter()
        candidate.fit(frame)
        fit_times.append(time.perf_counter() - start)

        start = time.perf_counter()
        output = candidate.transform(frame)
        transform_times.append(time.perf_counter() - start)
        generated_features = output.shape[1]
        resolved_backend = candidate.backend_

    median_transform = statistics.median(transform_times)
    return {
        "rows": rows,
        "months": months,
        "repeats": max(1, repeats),
        "generated_features": generated_features,
        "fit_seconds": {
            "median": statistics.median(fit_times),
            "min": min(fit_times),
            "max": max(fit_times),
            "runs": fit_times,
        },
        "transform_seconds": {
            "median": median_transform,
            "min": min(transform_times),
            "max": max(transform_times),
            "runs": transform_times,
        },
        "median_row_features_per_second": (
            rows * generated_features / max(median_transform, 1e-12)
        ),
        "resolved_backend": resolved_backend,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--backend", choices=["auto", "rust", "python"], default="auto")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.rows, args.months, args.backend, args.repeats)
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
