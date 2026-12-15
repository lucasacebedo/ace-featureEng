from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
import warnings
from collections.abc import Iterable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import openml
import pandas as pd
import psutil
import truststore
from risk_datasets import DATASETS_BY_KEY, RISK_DATASETS, RiskDataset
from risk_model_quality import conditional_forward_curve, nonlinear_synergy_analysis
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from varclus_ace import VarClusACE
from varclus_ace import native_available as varclus_native_available

from ace_feature_eng import AceFeatureEngineer, ComputationBudgetExceeded

truststore.inject_into_ssl()

SMOOTHING = 20.0
QUALITY_TRAIN_LIMIT = 100_000
QUALITY_TEST_LIMIT = 50_000


def _safe_sysctl(name: str) -> str | None:
    try:
        return subprocess.check_output(
            ["sysctl", "-n", name], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def system_info() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version,
        "logical_cores": os.cpu_count(),
        "physical_cores": psutil.cpu_count(logical=False),
        "memory_gb": round(vm.total / (1024**3), 3),
        "mac_cpu_brand": _safe_sysctl("machdep.cpu.brand_string"),
        "mac_hw_model": _safe_sysctl("hw.model"),
        "rayon_threads": os.environ.get("RAYON_NUM_THREADS"),
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
        "veclib_threads": os.environ.get("VECLIB_MAXIMUM_THREADS"),
        "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "varclus_native_available": bool(varclus_native_available()),
    }


def preflight_openml() -> None:
    """Fail fast if Python/OpenML cannot validate HTTPS on this machine."""
    try:
        dataset = openml.datasets.get_dataset(
            31,
            download_data=False,
            download_qualities=False,
        )
    except Exception as exc:
        raise RuntimeError(
            "OpenML HTTPS preflight failed before benchmarking. "
            "The suite uses the macOS system trust store via truststore. "
            f"Underlying error: {type(exc).__name__}: {exc}"
        ) from exc
    if int(dataset.dataset_id) != 31:
        raise RuntimeError("OpenML preflight returned an unexpected dataset id")


def _normalise_label(value: Any) -> str:
    return str(value).strip().lower()


def encode_binary_target(
    y: pd.Series,
    positive_hint: str | int | float | None,
) -> tuple[np.ndarray, Any]:
    values = pd.Series(y).reset_index(drop=True)
    observed = list(pd.unique(values.dropna()))
    if len(observed) != 2:
        raise ValueError(f"binary target required; found {len(observed)} classes: {observed!r}")

    positive = None
    if positive_hint is not None:
        hint = _normalise_label(positive_hint)
        for value in observed:
            if _normalise_label(value) == hint:
                positive = value
                break

    if positive is None:
        counts = values.value_counts(dropna=True)
        positive = counts.sort_values().index[0]

    encoded = (values == positive).to_numpy(dtype=np.int8)
    return encoded, positive


def stratified_limit(
    X: pd.DataFrame,
    y: np.ndarray,
    limit: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    if len(X) <= limit:
        return X.reset_index(drop=True), np.asarray(y)
    positions = np.arange(len(X))
    keep, _ = train_test_split(
        positions,
        train_size=limit,
        stratify=y,
        random_state=seed,
    )
    keep = np.sort(keep)
    return X.iloc[keep].reset_index(drop=True), np.asarray(y)[keep]


def _numeric_score(train: pd.Series, test: pd.Series) -> np.ndarray | None:
    train_numeric = pd.to_numeric(train, errors="coerce").to_numpy(dtype=np.float64)
    test_numeric = pd.to_numeric(test, errors="coerce").to_numpy(dtype=np.float64)
    finite = train_numeric[np.isfinite(train_numeric)]
    if finite.size < 2:
        return None
    median = float(np.median(finite))
    test_numeric = np.where(np.isfinite(test_numeric), test_numeric, median)
    if np.nanmax(test_numeric) - np.nanmin(test_numeric) <= 1e-12:
        return None
    return test_numeric


def _categorical_score(
    train: pd.Series,
    test: pd.Series,
    y_train: np.ndarray,
) -> np.ndarray | None:
    train_key = train.astype("string").fillna("__MISSING__")
    test_key = test.astype("string").fillna("__MISSING__")
    if train_key.nunique(dropna=False) <= 1:
        return None
    prior = float(np.mean(y_train))
    stats = pd.DataFrame(
        {
            "key": train_key.to_numpy(dtype=object),
            "y": np.asarray(y_train, dtype=np.float64),
        }
    ).groupby("key", sort=False, observed=True)["y"].agg(["sum", "count"])
    lookup = (stats["sum"] + SMOOTHING * prior) / (stats["count"] + SMOOTHING)
    return test_key.map(lookup).fillna(prior).to_numpy(dtype=np.float64)


def score_variable(
    train: pd.Series,
    test: pd.Series,
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    categorical: bool,
) -> tuple[float, float] | None:
    score = (
        _categorical_score(train, test, y_train)
        if categorical
        else _numeric_score(train, test)
    )
    if score is None or len(np.unique(score)) <= 1:
        return None
    try:
        auc = float(roc_auc_score(y_test, score))
        fpr, tpr, _ = roc_curve(y_test, score)
    except ValueError:
        return None
    return abs(2.0 * auc - 1.0), float(np.max(np.abs(tpr - fpr)))


def quality_table(
    stage: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    columns: Iterable[str],
    *,
    categorical_names: set[str] | None = None,
) -> pd.DataFrame:
    categorical_names = categorical_names or set()
    rows: list[dict[str, Any]] = []
    for name in columns:
        if name not in train.columns or name not in test.columns:
            continue
        train_series = train[name]
        forced_categorical = name in categorical_names
        inferred_categorical = not (
            pd.api.types.is_numeric_dtype(train_series)
            and not pd.api.types.is_bool_dtype(train_series)
        )
        result = score_variable(
            train_series,
            test[name],
            y_train,
            y_test,
            categorical=forced_categorical or inferred_categorical,
        )
        if result is None:
            continue
        gini, ks = result
        rows.append(
            {
                "stage": stage,
                "variable": name,
                "gini": gini,
                "ks": ks,
                "categorical_scoring": bool(forced_categorical or inferred_categorical),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["stage", "variable", "gini", "ks", "categorical_scoring"]
        )
    return pd.DataFrame(rows).sort_values(["gini", "ks"], ascending=False).reset_index(drop=True)


def summarise_quality(table: pd.DataFrame, prefix: str) -> dict[str, Any]:
    if table.empty:
        return {
            f"{prefix}_scored": 0,
            f"{prefix}_best_gini": math.nan,
            f"{prefix}_top10_mean_gini": math.nan,
            f"{prefix}_median_gini": math.nan,
            f"{prefix}_best_ks": math.nan,
            f"{prefix}_share_gini_ge_005": math.nan,
            f"{prefix}_share_gini_ge_010": math.nan,
            f"{prefix}_top_variables": "[]",
        }
    ginis = table["gini"].to_numpy(dtype=np.float64)
    top10 = ginis[: min(10, len(ginis))]
    top_names = table.head(10)["variable"].astype(str).tolist()
    return {
        f"{prefix}_scored": int(len(table)),
        f"{prefix}_best_gini": float(ginis[0]),
        f"{prefix}_top10_mean_gini": float(np.mean(top10)),
        f"{prefix}_median_gini": float(np.median(ginis)),
        f"{prefix}_best_ks": float(table["ks"].max()),
        f"{prefix}_share_gini_ge_005": float(np.mean(ginis >= 0.05)),
        f"{prefix}_share_gini_ge_010": float(np.mean(ginis >= 0.10)),
        f"{prefix}_top_variables": json.dumps(top_names),
    }


def _dataset_target(dataset: Any, spec: RiskDataset) -> str:
    target = spec.target or dataset.default_target_attribute
    if target:
        return str(target)
    raise ValueError(
        f"OpenML dataset {spec.openml_id} has no default target; add it to risk_datasets.py"
    )


def load_dataset(spec: RiskDataset) -> tuple[pd.DataFrame, pd.Series, str, float]:
    started = time.perf_counter()
    dataset = openml.datasets.get_dataset(
        spec.openml_id,
        download_data=True,
        download_qualities=False,
    )
    target = _dataset_target(dataset, spec)
    X, y, _, _ = dataset.get_data(target=target, dataset_format="dataframe")
    elapsed = time.perf_counter() - started
    X = pd.DataFrame(X).reset_index(drop=True)
    X.columns = [str(column) for column in X.columns]
    y = pd.Series(y).reset_index(drop=True)
    valid = ~y.isna()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)
    return X, y, target, elapsed


def _feature_discrete_names(fe: AceFeatureEngineer) -> set[str]:
    names: set[str] = set()
    for spec in getattr(fe, "feature_specs_", []):
        if str(spec.get("output_kind", "")) == "category_code":
            names.add(str(spec["name"]))
    return names


def _timed(callable_obj):
    started = time.perf_counter()
    value = callable_obj()
    return value, time.perf_counter() - started


def benchmark_one(
    spec: RiskDataset,
    *,
    seed: int,
    test_size: float,
    require_native: bool,
    quality_train_limit: int,
    quality_test_limit: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    record: dict[str, Any] = {**asdict(spec), "status": "started", "error": ""}
    variable_tables: list[pd.DataFrame] = []

    X, y_raw, target_name, download_seconds = load_dataset(spec)
    y, positive_label = encode_binary_target(y_raw, spec.positive_label)
    record.update(
        {
            "target": target_name,
            "positive_label_resolved": str(positive_label),
            "rows": int(len(X)),
            "raw_features": int(X.shape[1]),
            "event_rate": float(np.mean(y)),
            "download_seconds": float(download_seconds),
        }
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = np.asarray(y_train, dtype=np.int8)
    y_test = np.asarray(y_test, dtype=np.int8)

    quality_train, quality_y_train = stratified_limit(
        X_train, y_train, quality_train_limit, seed
    )
    quality_test, quality_y_test = stratified_limit(
        X_test, y_test, quality_test_limit, seed + 1
    )

    raw_quality, raw_quality_seconds = _timed(
        lambda: quality_table(
            "raw",
            quality_train,
            quality_test,
            quality_y_train,
            quality_y_test,
            [str(c) for c in quality_train.columns],
        )
    )
    variable_tables.append(raw_quality.assign(dataset=spec.key, openml_id=spec.openml_id))
    record.update(summarise_quality(raw_quality, "raw"))
    record["raw_quality_seconds"] = float(raw_quality_seconds)

    fe = AceFeatureEngineer()
    warning_messages: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, fe_fit_seconds = _timed(lambda: fe.fit(X_train, y_train))
            warning_messages = [str(item.message) for item in caught]
    except ComputationBudgetExceeded as exc:
        record.update(
            {
                "status": "feature_eng_refused_by_default_budget",
                "error": str(exc),
            }
        )
        return record, pd.concat(variable_tables, ignore_index=True)

    if require_native and getattr(fe, "backend_", None) != "rust":
        raise RuntimeError(
            f"ace-featureEng did not resolve to Rust backend: {getattr(fe, 'backend_reason_', '')}"
        )

    fe_train, fe_train_transform_seconds = _timed(lambda: fe.transform(X_train))
    fe_train_internal = dict(getattr(fe, "last_transform_timings_", {}))
    fe_test, fe_test_transform_seconds = _timed(lambda: fe.transform(X_test))
    fe_test_internal = dict(getattr(fe, "last_transform_timings_", {}))
    fe_train = pd.DataFrame(fe_train).reset_index(drop=True)
    fe_test = pd.DataFrame(fe_test).reset_index(drop=True)
    fe_train.columns = [str(c) for c in fe_train.columns]
    fe_test.columns = [str(c) for c in fe_test.columns]

    generated_names = [str(name) for name in fe.generated_feature_names_]
    generated_discrete = _feature_discrete_names(fe)
    generated_names_present = [name for name in generated_names if name in fe_train.columns]
    generated_train = fe_train.loc[:, generated_names_present]
    generated_test = fe_test.loc[:, generated_names_present]

    qg_train, qg_y_train = stratified_limit(
        generated_train, y_train, quality_train_limit, seed
    )
    qg_test, qg_y_test = stratified_limit(
        generated_test, y_test, quality_test_limit, seed + 1
    )
    generated_quality, fe_quality_seconds = _timed(
        lambda: quality_table(
            "feature_eng_generated",
            qg_train,
            qg_test,
            qg_y_train,
            qg_y_test,
            list(qg_train.columns),
            categorical_names=generated_discrete,
        )
    )
    variable_tables.append(
        generated_quality.assign(dataset=spec.key, openml_id=spec.openml_id)
    )

    record.update(
        {
            "fe_backend": getattr(fe, "backend_", None),
            "fe_device": getattr(fe, "device_", None),
            "fe_backend_reason": getattr(fe, "backend_reason_", None),
            "fe_effort": getattr(fe, "effort_", None),
            "fe_fit_seconds": float(fe_fit_seconds),
            "fe_train_transform_seconds": float(fe_train_transform_seconds),
            "fe_test_transform_seconds": float(fe_test_transform_seconds),
            "fe_total_compute_seconds": float(
                fe_fit_seconds + fe_train_transform_seconds + fe_test_transform_seconds
            ),
            "fe_generated_features": int(len(generated_names)),
            "fe_total_features": int(fe_train.shape[1]),
            "fe_warning": " | ".join(warning_messages),
            "fe_quality_seconds": float(fe_quality_seconds),
        }
    )
    for key, value in getattr(fe, "fit_timings_", {}).items():
        record[f"fe_internal_fit_{key}_seconds"] = float(value)
    for key, value in fe_train_internal.items():
        if isinstance(value, (int, float)):
            metric = (
                f"fe_internal_train_{key}_seconds"
                if key not in {"rows", "chunks"}
                else f"fe_internal_train_{key}"
            )
            record[metric] = value
    for key, value in fe_test_internal.items():
        if isinstance(value, (int, float)):
            metric = (
                f"fe_internal_test_{key}_seconds"
                if key not in {"rows", "chunks"}
                else f"fe_internal_test_{key}"
            )
            record[metric] = value

    record.update(summarise_quality(generated_quality, "fe_generated"))
    raw_top10 = record.get("raw_top10_mean_gini")
    fe_top10 = record.get("fe_generated_top10_mean_gini")
    if isinstance(raw_top10, (int, float)) and isinstance(fe_top10, (int, float)):
        record["fe_top10_gini_gain_vs_raw"] = float(fe_top10 - raw_top10)

    selector = VarClusACE()
    _, varclus_fit_seconds = _timed(lambda: selector.fit(fe_train, y_train))
    if require_native and not bool(getattr(selector, "native_available_", False)):
        raise RuntimeError("ace-varclus native extension is unavailable")

    selected_train_matrix, varclus_train_transform_seconds = _timed(
        lambda: selector.transform(fe_train)
    )
    selected_test_matrix, varclus_test_transform_seconds = _timed(
        lambda: selector.transform(fe_test)
    )
    selected_names = [str(name) for name in selector.selected_features_]
    selected_names = [name for name in selected_names if name in fe_train.columns]

    selected_train = fe_train.loc[:, selected_names]
    selected_test = fe_test.loc[:, selected_names]
    qs_train, qs_y_train = stratified_limit(
        selected_train, y_train, quality_train_limit, seed
    )
    qs_test, qs_y_test = stratified_limit(
        selected_test, y_test, quality_test_limit, seed + 1
    )
    selected_quality, varclus_quality_seconds = _timed(
        lambda: quality_table(
            "varclus_selected",
            qs_train,
            qs_test,
            qs_y_train,
            qs_y_test,
            selected_names,
            categorical_names=generated_discrete,
        )
    )
    variable_tables.append(
        selected_quality.assign(dataset=spec.key, openml_id=spec.openml_id)
    )

    univariate_lookup = {
        str(row.variable): float(row.gini)
        for row in selected_quality.itertuples(index=False)
    }
    model_train_frame, model_y_train = stratified_limit(
        pd.DataFrame(np.asarray(selected_train_matrix)),
        y_train,
        quality_train_limit,
        seed,
    )
    model_test_frame, model_y_test = stratified_limit(
        pd.DataFrame(np.asarray(selected_test_matrix)),
        y_test,
        quality_test_limit,
        seed + 1,
    )
    model_curve, model_summary = conditional_forward_curve(
        model_train_frame.to_numpy(dtype=np.float64),
        model_test_frame.to_numpy(dtype=np.float64),
        model_y_train,
        model_y_test,
        selected_names,
        univariate_lookup,
        seed=seed,
        max_steps=32,
    )
    if not model_curve.empty:
        model_curve["dataset"] = spec.key
        model_curve["openml_id"] = spec.openml_id
        model_curve["stage"] = "conditional_forward"
        variable_tables.append(model_curve)

    nonlinear_details, nonlinear_summary = nonlinear_synergy_analysis(
        model_train_frame.to_numpy(dtype=np.float64),
        model_test_frame.to_numpy(dtype=np.float64),
        model_y_train,
        model_y_test,
        selected_names,
        univariate_lookup,
        seed=seed,
    )
    if not nonlinear_details.empty:
        nonlinear_details["dataset"] = spec.key
        nonlinear_details["openml_id"] = spec.openml_id
        nonlinear_details["stage"] = "nonlinear_synergy"
        variable_tables.append(nonlinear_details)

    structure_summary = dict(getattr(selector.cluster_model_, "structure_summary", {}) or {})
    generated_set = set(generated_names)
    record.update(
        {
            "varclus_backend": getattr(selector, "backend_", None),
            "varclus_clusters": int(len(selector.cluster_model_.clusters)),
            "varclus_structure_total_variation_explained": structure_summary.get(
                "total_variation_explained"
            ),
            "varclus_structure_proportion_variation_explained": structure_summary.get(
                "proportion_variation_explained"
            ),
            "varclus_structure_min_cluster_proportion_explained": structure_summary.get(
                "minimum_cluster_proportion_explained"
            ),
            "varclus_structure_max_second_eigenvalue": structure_summary.get(
                "maximum_second_eigenvalue"
            ),
            "varclus_structure_min_rs_own": structure_summary.get(
                "minimum_rs_own"
            ),
            "varclus_structure_max_one_minus_r2_ratio": structure_summary.get(
                "maximum_one_minus_r2_ratio"
            ),
            "varclus_mean_abs_within_cluster_corr": structure_summary.get(
                "mean_abs_within_cluster_correlation"
            ),
            "varclus_mean_abs_between_cluster_corr": structure_summary.get(
                "mean_abs_between_cluster_correlation"
            ),
            "varclus_mean_abs_intercluster_component_corr": structure_summary.get(
                "mean_abs_intercluster_component_correlation"
            ),
            "varclus_device": getattr(selector, "device_", None),
            "varclus_backend_reason": getattr(selector, "backend_reason_", None),
            "varclus_fit_seconds": float(varclus_fit_seconds),
            "varclus_train_transform_seconds": float(varclus_train_transform_seconds),
            "varclus_test_transform_seconds": float(varclus_test_transform_seconds),
            "varclus_total_compute_seconds": float(
                varclus_fit_seconds
                + varclus_train_transform_seconds
                + varclus_test_transform_seconds
            ),
            "varclus_selected_features": int(len(selected_names)),
            "varclus_selected_generated_features": int(
                sum(name in generated_set for name in selected_names)
            ),
            "varclus_compression_ratio": float(
                len(selected_names) / max(fe_train.shape[1], 1)
            ),
            "varclus_quality_seconds": float(varclus_quality_seconds),
            "pipeline_total_compute_seconds": float(
                fe_fit_seconds
                + fe_train_transform_seconds
                + fe_test_transform_seconds
                + varclus_fit_seconds
                + varclus_train_transform_seconds
                + varclus_test_transform_seconds
            ),
            "status": "ok",
        }
    )
    record.update(summarise_quality(selected_quality, "varclus_selected"))
    record.update(model_summary)
    record.update(nonlinear_summary)
    selected_top10 = record.get("varclus_selected_top10_mean_gini")
    if isinstance(fe_top10, (int, float)) and isinstance(selected_top10, (int, float)):
        record["varclus_top10_gini_retention"] = float(
            selected_top10 / fe_top10 if abs(fe_top10) > 1e-12 else math.nan
        )

    if hasattr(selector, "timings_"):
        for key, value in selector.timings_.items():
            record[f"varclus_internal_{key}_seconds"] = float(value)

    return record, pd.concat(variable_tables, ignore_index=True)


def _markdown_summary(results: pd.DataFrame, info: dict[str, Any]) -> str:
    columns = [
        "key",
        "rows",
        "raw_features",
        "fe_generated_features",
        "fe_total_compute_seconds",
        "fe_generated_top10_mean_gini",
        "varclus_clusters",
        "varclus_selected_features",
        "varclus_total_compute_seconds",
        "varclus_selected_top10_mean_gini",
        "varclus_mean_abs_within_cluster_corr",
        "varclus_mean_abs_between_cluster_corr",
        "varclus_structure_max_one_minus_r2_ratio",
        "model_full_gini",
        "model_min_features_99pct_gini",
        "model_low_gini_synergy_count",
        "tree_model_full_gini",
        "tree_min_features_99pct_gini",
        "tree_low_gini_synergy_count",
        "status",
        "error",
    ]
    available = [column for column in columns if column in results.columns]
    display = results.loc[:, available].copy()
    numeric = display.select_dtypes(include=[np.number]).columns
    display.loc[:, numeric] = display.loc[:, numeric].round(4)

    lines = [
        "# ace-featureEng risk benchmark",
        "",
        f"Generated: {info['timestamp_utc']}",
        f"Machine: {info.get('mac_cpu_brand') or info.get('processor') or info.get('machine')}",
        f"Logical cores: {info.get('logical_cores')}",
        f"RAM GB: {info.get('memory_gb')}",
        "",
        "Library timing excludes dataset download and the separate quality-scoring pass.",
        "",
        "~~~text",
        display.to_string(index=False),
        "~~~",
        "",
    ]
    ok = results[results["status"] == "ok"] if "status" in results else results
    if not ok.empty:
        lines.extend(
            [
                f"Completed datasets: {len(ok)} / {len(results)}",
                f"Median ace-featureEng compute seconds: {ok['fe_total_compute_seconds'].median():.4f}",
                f"Median generated features: {ok['fe_generated_features'].median():.1f}",
                f"Median VarClus selected features: {ok['varclus_selected_features'].median():.1f}",
            ]
        )
    return "\n".join(lines) + "\n"


def _warm_up(require_native: bool) -> None:
    rng = np.random.default_rng(42)
    n = 2_000
    y = rng.integers(0, 2, n)
    frame = pd.DataFrame(
        {
            "Current Balance": 1000 + y * 300 + rng.normal(0, 100, n),
            "Current Limit": rng.choice([1000.0, 2500.0, 5000.0], n),
            "Days Since Last Payment": rng.integers(0, 180, n),
            "Region Segment": rng.choice(["north", "south", "east"], n),
        }
    )
    fe = AceFeatureEngineer()
    transformed = fe.fit_transform(frame, y)
    selector = VarClusACE()
    selector.fit(transformed, y)
    if require_native and getattr(fe, "backend_", None) != "rust":
        raise RuntimeError(f"warm-up did not use Rust: {getattr(fe, 'backend_reason_', '')}")
    if require_native and not bool(getattr(selector, "native_available_", False)):
        raise RuntimeError("warm-up: ace-varclus native extension unavailable")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark ace-featureEng and ace-varclus on public risk datasets."
    )
    parser.add_argument("--datasets", default="all", help="Comma-separated dataset keys or 'all'.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--quality-train-limit", type=int, default=QUALITY_TRAIN_LIMIT)
    parser.add_argument("--quality-test-limit", type=int, default=QUALITY_TEST_LIMIT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-python-fallback", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_native = not args.allow_python_fallback
    keys = [dataset.key for dataset in RISK_DATASETS]
    if args.datasets != "all":
        requested = [item.strip() for item in args.datasets.split(",") if item.strip()]
        unknown = sorted(set(requested) - set(DATASETS_BY_KEY))
        if unknown:
            raise SystemExit(f"Unknown dataset keys: {unknown}; available: {keys}")
        keys = requested

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or (Path(__file__).parent / "results" / timestamp)
    output_dir.mkdir(parents=True, exist_ok=True)

    info = system_info()
    (output_dir / "system_info.json").write_text(json.dumps(info, indent=2, default=str))

    print(json.dumps(info, indent=2, default=str))
    print("Checking OpenML HTTPS...")
    preflight_openml()
    print("OpenML HTTPS: OK")
    print("Warming native libraries...")
    _warm_up(require_native=require_native)

    results: list[dict[str, Any]] = []
    quality_tables: list[pd.DataFrame] = []
    for position, key in enumerate(keys, start=1):
        spec = DATASETS_BY_KEY[key]
        print(f"\n[{position}/{len(keys)}] {spec.label} (OpenML {spec.openml_id})")
        try:
            record, quality = benchmark_one(
                spec,
                seed=args.seed,
                test_size=args.test_size,
                require_native=require_native,
                quality_train_limit=args.quality_train_limit,
                quality_test_limit=args.quality_test_limit,
            )
        except Exception as exc:
            record = {
                **asdict(spec),
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            quality = pd.DataFrame()
        results.append(record)
        if not quality.empty:
            quality_tables.append(quality)

        current = pd.DataFrame(results)
        current.to_csv(output_dir / "datasets.csv", index=False)
        if quality_tables:
            pd.concat(quality_tables, ignore_index=True).to_csv(
                output_dir / "variables.csv", index=False
            )
        print(
            json.dumps(
                {
                    "status": record.get("status"),
                    "rows": record.get("rows"),
                    "fe_generated_features": record.get("fe_generated_features"),
                    "fe_seconds": record.get("fe_total_compute_seconds"),
                    "fe_top10_gini": record.get("fe_generated_top10_mean_gini"),
                    "varclus_clusters": record.get("varclus_clusters"),
                    "varclus_selected_features": record.get("varclus_selected_features"),
                    "varclus_seconds": record.get("varclus_total_compute_seconds"),
                    "varclus_top10_gini": record.get("varclus_selected_top10_mean_gini"),
                    "varclus_within_corr": record.get("varclus_mean_abs_within_cluster_corr"),
                    "varclus_between_corr": record.get("varclus_mean_abs_between_cluster_corr"),
                    "varclus_max_rs_ratio": record.get("varclus_structure_max_one_minus_r2_ratio"),
                    "model_full_gini": record.get("model_full_gini"),
                    "model_min_features_95pct_gini": record.get("model_min_features_95pct_gini"),
                    "model_min_features_99pct_gini": record.get("model_min_features_99pct_gini"),
                    "model_low_gini_synergy_count": record.get("model_low_gini_synergy_count"),
                    "tree_model_full_gini": record.get("tree_model_full_gini"),
                    "tree_min_features_99pct_gini": record.get("tree_min_features_99pct_gini"),
                    "tree_low_gini_synergy_count": record.get("tree_low_gini_synergy_count"),
                    "error": record.get("error"),
                },
                indent=2,
                default=str,
            )
        )

    results_frame = pd.DataFrame(results)
    results_frame.to_csv(output_dir / "datasets.csv", index=False)
    results_frame.to_json(output_dir / "datasets.json", orient="records", indent=2)
    if quality_tables:
        pd.concat(quality_tables, ignore_index=True).to_csv(
            output_dir / "variables.csv", index=False
        )
    summary = _markdown_summary(results_frame, info)
    (output_dir / "SUMMARY.md").write_text(summary)
    print("\n" + summary)
    print(f"Results: {output_dir.resolve()}")

    ok_count = int((results_frame.get("status") == "ok").sum())
    expected_count = len(keys)
    if ok_count < expected_count:
        print(
            f"WARNING: only {ok_count} of {expected_count} requested datasets completed "
            "successfully; inspect datasets.csv.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
