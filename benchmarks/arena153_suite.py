from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
import traceback
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import openml
import pandas as pd
import truststore
from arena153_datasets import OPENML_ARENA153_IDS
from sklearn.model_selection import train_test_split
from varclus_ace import VarClusACE
from varclus_ace import native_available as varclus_native_available

from ace_feature_eng import AceFeatureEngineer, ComputationBudgetExceeded

truststore.inject_into_ssl()


def _rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / 1024.0 if sys.platform != "darwin" else value / (1024.0 * 1024.0)


def _save(records: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    frame.to_csv(out_dir / "arena153_latest.csv", index=False)
    ok = int((frame.get("status") == "ok").sum()) if not frame.empty else 0
    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "datasets_requested": len(OPENML_ARENA153_IDS),
        "datasets_attempted": len(records),
        "ok": ok,
        "failed": len(records) - ok,
        "native_varclus_available": bool(varclus_native_available()),
        "median_fe_seconds": (
            float(frame.loc[frame["status"] == "ok", "fe_total_seconds"].median())
            if ok and "fe_total_seconds" in frame else None
        ),
        "median_varclus_seconds": (
            float(frame.loc[frame["status"] == "ok", "varclus_total_seconds"].median())
            if ok and "varclus_total_seconds" in frame else None
        ),
        "status_counts": frame["status"].value_counts(dropna=False).to_dict()
        if not frame.empty else {},
        "errors": [
            {
                "openml_id": int(row["openml_id"]),
                "name": row.get("name"),
                "status": row.get("status"),
                "error_type": row.get("error_type"),
                "error": str(row.get("error", ""))[-1200:],
            }
            for row in records
            if row.get("status") != "ok"
        ],
    }
    (out_dir / "arena153_latest_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )


def _load(openml_id: int) -> tuple[pd.DataFrame, pd.Series, Any]:
    dataset = openml.datasets.get_dataset(
        openml_id,
        download_data=True,
        download_qualities=False,
    )
    target = dataset.default_target_attribute
    if not target:
        raise ValueError(f"OpenML dataset {openml_id} has no default target")
    X, y, _, _ = dataset.get_data(target=str(target), dataset_format="dataframe")
    X = pd.DataFrame(X).reset_index(drop=True)
    X.columns = [str(c) for c in X.columns]
    y = pd.Series(y).reset_index(drop=True)
    valid = ~y.isna()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)
    return X, y, dataset


def _categorical_count(X: pd.DataFrame) -> int:
    count = 0
    for _, series in X.items():
        dtype = series.dtype
        if (
            pd.api.types.is_object_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
        ):
            count += 1
    return count


def _run_one(openml_id: int, seed: int) -> dict[str, Any]:
    record: dict[str, Any] = {
        "openml_id": openml_id,
        "status": "started",
        "error_type": "",
        "error": "",
    }
    overall = time.perf_counter()
    stage = "load"
    try:
        load_started = time.perf_counter()
        X, y_raw, dataset = _load(openml_id)
        record["download_seconds"] = time.perf_counter() - load_started
        record["name"] = str(dataset.name)
        record["target"] = str(dataset.default_target_attribute)
        classes, y = np.unique(y_raw.astype("string"), return_inverse=True)
        if len(classes) < 2:
            raise ValueError(f"target has only {len(classes)} class")
        record.update(
            {
                "rows": int(len(X)),
                "raw_features": int(X.shape[1]),
                "classes": int(len(classes)),
                "categorical_features": int(_categorical_count(X)),
                "missing_cells": int(X.isna().to_numpy().sum()),
                "rss_mb_before": _rss_mb(),
            }
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=seed,
            stratify=y,
        )
        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True)
        y_train = np.asarray(y_train)
        y_test = np.asarray(y_test)

        stage = "feature_eng"
        fe = AceFeatureEngineer()
        fe_started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit_started = time.perf_counter()
            fe.fit(X_train, y_train)
            record["fe_fit_seconds"] = time.perf_counter() - fit_started
            train_started = time.perf_counter()
            fe_train = fe.transform(X_train)
            record["fe_train_transform_seconds"] = time.perf_counter() - train_started
            test_started = time.perf_counter()
            fe_test = fe.transform(X_test)
            record["fe_test_transform_seconds"] = time.perf_counter() - test_started
            record["fe_warnings"] = " | ".join(str(w.message) for w in caught)
        record["fe_total_seconds"] = time.perf_counter() - fe_started
        record["fe_backend"] = str(getattr(fe, "backend_", ""))
        record["fe_backend_reason"] = str(getattr(fe, "backend_reason_", ""))
        record["fe_generated_features"] = int(len(fe.generated_feature_names_))
        if record["fe_backend"] != "rust":
            raise RuntimeError(
                f"ace-featureEng fallback: {record['fe_backend_reason']}"
            )
        for key, value in getattr(fe, "fit_timings_", {}).items():
            record[f"fe_internal_{key}_seconds"] = float(value)

        fe_train = pd.DataFrame(fe_train).reset_index(drop=True)
        fe_test = pd.DataFrame(fe_test).reset_index(drop=True)
        fe_train.columns = [str(c) for c in fe_train.columns]
        fe_test.columns = [str(c) for c in fe_test.columns]

        stage = "varclus"
        selector = VarClusACE()
        vc_started = time.perf_counter()
        vc_fit_started = time.perf_counter()
        selector.fit(fe_train, y_train)
        record["varclus_fit_seconds"] = time.perf_counter() - vc_fit_started
        vc_train_started = time.perf_counter()
        selector.transform(fe_train)
        record["varclus_train_transform_seconds"] = time.perf_counter() - vc_train_started
        vc_test_started = time.perf_counter()
        selector.transform(fe_test)
        record["varclus_test_transform_seconds"] = time.perf_counter() - vc_test_started
        record["varclus_total_seconds"] = time.perf_counter() - vc_started
        record["varclus_backend"] = str(getattr(selector, "backend_", ""))
        record["varclus_backend_reason"] = str(
            getattr(selector, "backend_reason_", "")
        )
        record["varclus_native_available"] = bool(
            getattr(selector, "native_available_", False)
        )
        record["varclus_selected_features"] = int(
            len(selector.selected_feature_indices_)
        )
        if not record["varclus_native_available"]:
            raise RuntimeError("ace-varclus native extension unavailable")
        for key, value in getattr(selector, "timings_", {}).items():
            record[f"varclus_internal_{key}_seconds"] = float(value)

        record["rss_mb_after"] = _rss_mb()
        record["status"] = "ok"
    except ComputationBudgetExceeded as exc:
        record["status"] = "fe_budget_refusal"
        record["error_type"] = type(exc).__name__
        record["error"] = str(exc)
    except Exception as exc:
        record["status"] = f"{stage}_error"
        record["error_type"] = type(exc).__name__
        record["error"] = f"{exc}\n{traceback.format_exc(limit=5)}"[-4000:]
    record["wall_seconds"] = time.perf_counter() - overall
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", default="benchmarks/results/arena153")
    args = parser.parse_args()
    ids = OPENML_ARENA153_IDS[args.start :]
    if args.limit is not None:
        ids = ids[: args.limit]
    out_dir = Path(args.output_dir)
    records: list[dict[str, Any]] = []
    print(
        json.dumps(
            {
                "suite": "arena153",
                "datasets": len(ids),
                "full_suite_size": len(OPENML_ARENA153_IDS),
                "native_varclus_available": bool(varclus_native_available()),
            },
            indent=2,
        ),
        flush=True,
    )
    for position, openml_id in enumerate(ids, start=1):
        print(f"[{position}/{len(ids)}] OpenML {openml_id}", flush=True)
        record = _run_one(openml_id, args.seed)
        records.append(record)
        print(
            json.dumps(
                {
                    key: record.get(key)
                    for key in (
                        "openml_id",
                        "name",
                        "rows",
                        "raw_features",
                        "classes",
                        "fe_total_seconds",
                        "varclus_total_seconds",
                        "status",
                        "error_type",
                    )
                },
                default=str,
                indent=2,
            ),
            flush=True,
        )
        _save(records, out_dir)

    ok = sum(record["status"] == "ok" for record in records)
    print(f"Completed: {ok}/{len(records)} OK", flush=True)
    return 0 if ok == len(records) else 2


if __name__ == "__main__":
    raise SystemExit(main())
