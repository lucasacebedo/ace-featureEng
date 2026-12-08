from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ace_feature_eng import AceFeatureEngineer


def synthetic(rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Current Balance": rng.gamma(2, 800, rows),
        "Current Limit": rng.choice([500, 1000, 2500, 5000, 10000], rows),
        "Average Balance L3M": rng.gamma(2, 700, rows),
        "Average Balance L6M": rng.gamma(2, 750, rows),
        "Payment Amount": rng.gamma(2, 150, rows),
        "Payment Due Amount": rng.gamma(2, 130, rows),
        "Current Arrears": rng.choice([0, 0, 0, 0, 50, 100, 250, 500], rows),
        "Days Since Last Payment": rng.integers(0, 500, rows),
        "Months Since Account Opened": rng.integers(1, 240, rows),
        "Worst Status L6M": rng.integers(0, 6, rows),
        "Number Payment Reversals L3M": rng.poisson(0.4, rows),
        "Number Broken Promises L3M": rng.poisson(0.2, rows),
        "Region Segment": rng.choice([f"seg_{i}" for i in range(12)], rows),
        "Address Confirmed Flag": rng.choice([False, True], rows),
    })


def run(rows: int, backend: str) -> dict:
    X = synthetic(rows)
    eng = AceFeatureEngineer(backend=backend, keep_original=False)
    t0 = time.perf_counter()
    eng.fit(X)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = eng.transform(X)
    transform_s = time.perf_counter() - t0
    return {
        "rows": rows, "input_features": X.shape[1], "generated_features": out.shape[1],
        "fit_seconds": fit_s, "transform_seconds": transform_s,
        "row_features_per_second": rows * out.shape[1] / max(transform_s, 1e-12),
        "backend": eng.backend_, "backend_reason": eng.backend_reason_,
        "python": platform.python_version(), "platform": platform.platform(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=100_000)
    p.add_argument("--backend", default="auto", choices=["auto", "rust", "gpu", "python"])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = run(args.rows, args.backend)
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
