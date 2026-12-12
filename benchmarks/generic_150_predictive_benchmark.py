from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
from generic_150_datasets import OPENML_GENERIC_150_IDS
from generic_150_suite import dataset_profile, encode_target, load_openml
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, label_binarize
from varclus_ace import VarClusACE
from xgboost import XGBClassifier

from ace_feature_eng import AceFeatureEngineer

EXPERIMENTS = ("raw_xgb", "ace_fe_xgb", "ace_fe_varclus_xgb")
ROOT = Path(__file__).resolve().parents[1]


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_sha(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def _safe_sysctl(name: str) -> str | None:
    try:
        return subprocess.check_output(
            ["sysctl", "-n", name],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def system_info() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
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
        "ace_feature_eng_sha": _git_sha(ROOT),
        "ace_varclus_sha": (
            os.environ.get("ACE_VARCLUS_SHA")
            or _git_sha(
                Path(
                    os.environ.get(
                        "ACE_VARCLUS_DIR",
                        ROOT / ".bench_deps" / "ace-varclus",
                    )
                )
            )
        ),
        "versions": {
            name: _package_version(name)
            for name in (
                "ace-feature-eng",
                "varclus-ace",
                "xgboost",
                "scikit-learn",
                "numpy",
                "pandas",
                "openml",
            )
        },
    }


def _openml_cache_file(openml_id: int) -> Path:
    return (
        Path.home()
        / ".openml"
        / "org"
        / "openml"
        / "www"
        / "datasets"
        / str(openml_id)
        / f"dataset_{openml_id}.pq"
    )


def _load_openml_with_retry(openml_id: int):
    try:
        return load_openml(openml_id)
    except Exception as first:
        cache_file = _openml_cache_file(openml_id)
        if not cache_file.exists():
            raise
        try:
            cache_file.unlink()
        except OSError as cleanup_error:
            raise first from cleanup_error
        return load_openml(openml_id)


def _stratified_cap(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    max_rows: int | None,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    if max_rows is None or len(X) <= max_rows:
        return X, y
    indices = np.arange(len(X), dtype=np.int64)
    keep, _ = train_test_split(
        indices,
        train_size=int(max_rows),
        stratify=y,
        random_state=seed,
    )
    keep = np.sort(keep)
    return X.iloc[keep].reset_index(drop=True), y[keep]


def _split(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    test_size: float,
    seed: int,
):
    classes, counts = np.unique(y, return_counts=True)
    if np.min(counts) < 2:
        raise ValueError("at least one target class has fewer than two rows")

    n_classes = len(classes)
    requested = int(math.ceil(len(y) * float(test_size)))
    n_test = max(requested, n_classes)
    n_test = min(n_test, len(y) - n_classes)
    if n_test < n_classes or len(y) - n_test < n_classes:
        raise ValueError(
            "dataset is too small for a stratified split preserving every class"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=n_test,
        random_state=seed,
        stratify=y,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        np.asarray(y_train, dtype=np.int32),
        np.asarray(y_test, dtype=np.int32),
    )


def _normalize_for_xgb(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    train = pd.DataFrame(train).copy()
    test = pd.DataFrame(test).copy()
    train.columns = [str(column) for column in train.columns]
    test.columns = [str(column) for column in test.columns]

    numeric = [
        column
        for column in train.columns
        if pd.api.types.is_numeric_dtype(train[column])
        and not pd.api.types.is_bool_dtype(train[column])
    ]
    categorical = [column for column in train.columns if column not in numeric]

    if numeric:
        train.loc[:, numeric] = train.loc[:, numeric].replace(
            [np.inf, -np.inf],
            np.nan,
        )
        test.loc[:, numeric] = test.loc[:, numeric].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    for column in categorical:
        train[column] = train[column].astype("string").fillna("__MISSING__")
        test[column] = test[column].astype("string").fillna("__MISSING__")

    return train, test, numeric, categorical


def _fit_shared_encoder(train: pd.DataFrame, test: pd.DataFrame):
    train, test, numeric, categorical = _normalize_for_xgb(train, test)
    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                SimpleImputer(strategy="median", keep_empty_features=True),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    max_categories=256,
                    sparse_output=True,
                    dtype=np.float32,
                ),
                categorical,
            )
        )
    if not transformers:
        raise ValueError("dataset has no modelable input columns")

    encoder = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
    )
    started = time.perf_counter()
    X_train = encoder.fit_transform(train)
    X_test = encoder.transform(test)
    seconds = time.perf_counter() - started

    if sparse.issparse(X_train):
        X_train = X_train.tocsr().astype(np.float32, copy=False)
        X_test = X_test.tocsr().astype(np.float32, copy=False)
    else:
        X_train = sparse.csr_matrix(np.asarray(X_train, dtype=np.float32))
        X_test = sparse.csr_matrix(np.asarray(X_test, dtype=np.float32))

    return X_train, X_test, {
        "model_encoder_seconds": float(seconds),
        "logical_model_features": int(train.shape[1]),
        "model_input_features": int(X_train.shape[1]),
        "encoder_numeric_features": int(len(numeric)),
        "encoder_categorical_features": int(len(categorical)),
        "encoder": "median_numeric+bounded256_onehot",
    }


def _macro_ks(y: np.ndarray, probabilities: np.ndarray, n_classes: int) -> float:
    values: list[float] = []
    for class_index in range(n_classes):
        binary = (y == class_index).astype(np.int8)
        fpr, tpr, _ = roc_curve(binary, probabilities[:, class_index])
        values.append(float(np.max(np.abs(tpr - fpr))))
    return float(np.mean(values))


def _metrics(
    y: np.ndarray,
    probabilities: np.ndarray,
    n_classes: int,
) -> dict[str, float | str]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if n_classes == 2:
        score = probabilities[:, 1]
        auc = float(roc_auc_score(y, score))
        fpr, tpr, _ = roc_curve(y, score)
        return {
            "metric_scope": "binary",
            "auc": auc,
            "gini": float(2.0 * auc - 1.0),
            "ks": float(np.max(np.abs(tpr - fpr))),
            "auprc": float(average_precision_score(y, score)),
            "log_loss": float(log_loss(y, score, labels=[0, 1])),
            "brier": float(brier_score_loss(y, score)),
            "accuracy": float(np.mean((score >= 0.5).astype(np.int8) == y)),
        }

    labels = np.arange(n_classes, dtype=np.int32)
    one_hot = label_binarize(y, classes=labels)
    auc = float(
        roc_auc_score(
            y,
            probabilities,
            labels=labels,
            multi_class="ovr",
            average="macro",
        )
    )
    return {
        "metric_scope": "multiclass_macro_ovr",
        "auc": auc,
        "gini": float(2.0 * auc - 1.0),
        "ks": _macro_ks(y, probabilities, n_classes),
        "auprc": float(
            average_precision_score(one_hot, probabilities, average="macro")
        ),
        "log_loss": float(log_loss(y, probabilities, labels=labels)),
        "brier": float(
            np.mean(np.sum(np.square(one_hot - probabilities), axis=1))
        ),
        "accuracy": float(np.mean(np.argmax(probabilities, axis=1) == y)),
    }


def _fit_xgb(
    X_train,
    X_test,
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    threads: int,
    n_classes: int,
) -> dict[str, Any]:
    model = XGBClassifier(n_jobs=threads, random_state=seed)
    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started

    started = time.perf_counter()
    train_probability = model.predict_proba(X_train)
    test_probability = model.predict_proba(X_test)
    predict_seconds = time.perf_counter() - started

    train_metrics = _metrics(y_train, train_probability, n_classes)
    test_metrics = _metrics(y_test, test_probability, n_classes)
    out: dict[str, Any] = {
        "xgb_fit_seconds": float(fit_seconds),
        "xgb_predict_seconds": float(predict_seconds),
        "xgb_seconds": float(fit_seconds + predict_seconds),
        "xgb_model_params": json.dumps(
            model.get_params(),
            default=str,
            sort_keys=True,
        ),
    }
    out.update({f"train_{key}": value for key, value in train_metrics.items()})
    out.update({f"test_{key}": value for key, value in test_metrics.items()})
    out["gini_generalization_gap"] = float(
        float(train_metrics["gini"]) - float(test_metrics["gini"])
    )
    out["auprc_generalization_gap"] = float(
        float(train_metrics["auprc"]) - float(test_metrics["auprc"])
    )
    return out


def _fit_ace(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
):
    engineer = AceFeatureEngineer()

    started = time.perf_counter()
    engineer.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started

    started = time.perf_counter()
    train = engineer.transform(X_train)
    train_transform_seconds = time.perf_counter() - started

    started = time.perf_counter()
    test = engineer.transform(X_test)
    test_transform_seconds = time.perf_counter() - started

    business = dict(getattr(engineer, "business_semantics_", {}) or {})
    metadata = {
        "ace_feature_eng_fit_seconds": float(fit_seconds),
        "ace_feature_eng_train_transform_seconds": float(train_transform_seconds),
        "ace_feature_eng_test_transform_seconds": float(test_transform_seconds),
        "ace_feature_eng_seconds": float(
            fit_seconds + train_transform_seconds + test_transform_seconds
        ),
        "ace_backend": str(getattr(engineer, "backend_", "")),
        "ace_backend_reason": str(getattr(engineer, "backend_reason_", "")),
        "generated_features": int(len(engineer.generated_feature_names_)),
        "features_after_ace_fe": int(pd.DataFrame(train).shape[1]),
        "business_semantic_coverage": business.get("coverage"),
        "business_recognized_columns": business.get("recognized_columns"),
        "business_planned_features": business.get("planned_business_features"),
        "business_planned_window_features": business.get(
            "planned_business_window_features"
        ),
        "business_planned_relations": json.dumps(
            business.get("planned_business_relations", []),
            default=str,
        ),
    }
    return engineer, pd.DataFrame(train), pd.DataFrame(test), metadata


def _fit_varclus(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
    *,
    threads: int,
):
    selector = VarClusACE(n_jobs=threads, output="encoded")

    started = time.perf_counter()
    selected_train = selector.fit_transform(train, y_train)
    fit_transform_seconds = time.perf_counter() - started

    started = time.perf_counter()
    selected_test = selector.transform(test)
    test_transform_seconds = time.perf_counter() - started

    names = [str(name) for name in selector.get_feature_names_out()]
    input_width = int(train.shape[1])
    encoded_width = int(np.asarray(selected_train).shape[1])
    metadata = {
        "ace_varclus_fit_transform_seconds": float(fit_transform_seconds),
        "ace_varclus_test_transform_seconds": float(test_transform_seconds),
        "ace_varclus_seconds": float(
            fit_transform_seconds + test_transform_seconds
        ),
        "varclus_backend": str(getattr(selector, "backend_", "")),
        "varclus_backend_reason": str(
            getattr(selector, "backend_reason_", "")
        ),
        "varclus_clusters": int(
            len(getattr(selector.cluster_model_, "clusters", []))
        ),
        "varclus_selected_features": int(len(names)),
        "varclus_encoded_output_columns": encoded_width,
        "varclus_compression_ratio": float(len(names) / max(input_width, 1)),
        "structure_summary": json.dumps(
            selector.structure_summary(),
            default=str,
            sort_keys=True,
        ),
        "varclus_training_encoding": "OOF via fit_transform",
    }
    return (
        np.asarray(selected_train, dtype=np.float32),
        np.asarray(selected_test, dtype=np.float32),
        names,
        metadata,
    )


def _feature_rows(
    dataset: str,
    openml_id: int,
    engineer: AceFeatureEngineer,
    selected_varclus: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    plan = engineer.feature_plan()
    if not plan.empty:
        for item in plan.to_dict(orient="records"):
            rows.append(
                {
                    "openml_id": int(openml_id),
                    "dataset": dataset,
                    "experiment": "ace_fe_xgb",
                    "feature": str(item.get("name", "")),
                    "origin": "ace_generated",
                    "family": str(item.get("family", "")),
                    "business_relation": str(
                        item.get("business_relation", "")
                    ),
                    "priority": item.get("priority"),
                }
            )

    if selected_varclus is not None:
        generated = set(engineer.generated_feature_names_)
        for name in selected_varclus:
            rows.append(
                {
                    "openml_id": int(openml_id),
                    "dataset": dataset,
                    "experiment": "ace_fe_varclus_xgb",
                    "feature": str(name),
                    "origin": "ace_generated" if str(name) in generated else "raw",
                    "family": "",
                    "business_relation": "",
                    "priority": None,
                }
            )
    return rows


def _run_raw(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    threads: int,
    n_classes: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    train, test, encoder_meta = _fit_shared_encoder(X_train, X_test)
    model_meta = _fit_xgb(
        train,
        test,
        y_train,
        y_test,
        seed=seed,
        threads=threads,
        n_classes=n_classes,
    )
    return {
        "experiment": "raw_xgb",
        "generator": "raw",
        "generated_features": 0,
        "features_after_ace_fe": None,
        "business_semantic_coverage": None,
        "business_planned_features": None,
        **encoder_meta,
        **model_meta,
        "experiment_total_seconds": float(time.perf_counter() - started),
    }


def _run_ace_fe(
    ace_train: pd.DataFrame,
    ace_test: pd.DataFrame,
    ace_meta: dict[str, Any],
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    threads: int,
    n_classes: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    train, test, encoder_meta = _fit_shared_encoder(ace_train, ace_test)
    model_meta = _fit_xgb(
        train,
        test,
        y_train,
        y_test,
        seed=seed,
        threads=threads,
        n_classes=n_classes,
    )
    post_fe_seconds = time.perf_counter() - started
    return {
        "experiment": "ace_fe_xgb",
        "generator": "ace-featureEng",
        **ace_meta,
        **encoder_meta,
        **model_meta,
        "branch_post_fe_seconds": float(post_fe_seconds),
        "experiment_total_seconds": float(
            ace_meta["ace_feature_eng_seconds"] + post_fe_seconds
        ),
    }


def _run_ace_varclus(
    selected_train: np.ndarray,
    selected_test: np.ndarray,
    ace_meta: dict[str, Any],
    varclus_meta: dict[str, Any],
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    threads: int,
    n_classes: int,
) -> dict[str, Any]:
    model_meta = _fit_xgb(
        selected_train,
        selected_test,
        y_train,
        y_test,
        seed=seed,
        threads=threads,
        n_classes=n_classes,
    )
    return {
        "experiment": "ace_fe_varclus_xgb",
        "generator": "ace-featureEng + ace-varclus",
        **ace_meta,
        **varclus_meta,
        **model_meta,
        "logical_model_features": int(
            varclus_meta["varclus_selected_features"]
        ),
        "model_input_features": int(
            varclus_meta["varclus_encoded_output_columns"]
        ),
        "model_encoder_seconds": 0.0,
        "encoder": "ace-varclus encoded output",
        "experiment_total_seconds": float(
            ace_meta["ace_feature_eng_seconds"]
            + varclus_meta["ace_varclus_seconds"]
            + model_meta["xgb_seconds"]
        ),
    }


def enrich_against_raw(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame

    raw = frame.loc[
        (frame["experiment"] == "raw_xgb")
        & (frame["status"] == "ok")
    ].copy()
    if raw.empty:
        return frame.copy()

    baseline = raw[
        [
            "openml_id",
            "test_gini",
            "test_auc",
            "test_auprc",
            "model_input_features",
        ]
    ].rename(
        columns={
            "test_gini": "raw_test_gini",
            "test_auc": "raw_test_auc",
            "test_auprc": "raw_test_auprc",
            "model_input_features": "raw_model_input_features",
        }
    )
    result = frame.merge(baseline, on="openml_id", how="left")
    result["delta_test_gini_vs_raw"] = (
        pd.to_numeric(result["test_gini"], errors="coerce")
        - pd.to_numeric(result["raw_test_gini"], errors="coerce")
    )
    result["delta_test_auc_vs_raw"] = (
        pd.to_numeric(result["test_auc"], errors="coerce")
        - pd.to_numeric(result["raw_test_auc"], errors="coerce")
    )
    result["delta_test_auprc_vs_raw"] = (
        pd.to_numeric(result["test_auprc"], errors="coerce")
        - pd.to_numeric(result["raw_test_auprc"], errors="coerce")
    )
    generated = pd.to_numeric(
        result["generated_features"], errors="coerce"
    ).fillna(0.0)
    result["predictive_value_density"] = np.where(
        generated > 0,
        result["delta_test_gini_vs_raw"] / generated,
        np.nan,
    )
    raw_width = pd.to_numeric(
        result["raw_model_input_features"], errors="coerce"
    )
    width = pd.to_numeric(result["model_input_features"], errors="coerce")
    result["encoded_width_ratio_vs_raw"] = np.where(
        raw_width > 0,
        width / raw_width,
        np.nan,
    )
    return result


def aggregate_summary(
    results: pd.DataFrame,
    *,
    binary_only: bool,
) -> pd.DataFrame:
    ok = results.loc[results["status"] == "ok"].copy()
    if binary_only:
        ok = ok.loc[ok["classes"] == 2].copy()
    if ok.empty:
        return pd.DataFrame()

    pivot = ok.pivot_table(
        index="openml_id",
        columns="experiment",
        values="test_gini",
        aggfunc="first",
    )
    ranks = (
        pivot.rank(axis=1, ascending=False, method="average")
        .stack()
        .rename("dataset_gini_rank")
        .reset_index()
    )
    ok = ok.merge(ranks, on=["openml_id", "experiment"], how="left")

    needed = [item for item in EXPERIMENTS if item in pivot.columns]
    complete = pivot.dropna(subset=needed)
    wins = {item: 0 for item in EXPERIMENTS}
    for _, row in complete.iterrows():
        best = float(row.max())
        for experiment in needed:
            if abs(float(row[experiment]) - best) <= 1e-12:
                wins[experiment] += 1

    rows: list[dict[str, Any]] = []
    for experiment in EXPERIMENTS:
        group = ok.loc[ok["experiment"] == experiment]
        if group.empty:
            continue
        delta = pd.to_numeric(
            group["delta_test_gini_vs_raw"], errors="coerce"
        )
        rows.append(
            {
                "experiment": experiment,
                "completed_datasets": int(len(group)),
                "complete_triple_datasets": int(len(complete)),
                "gini_wins": int(wins.get(experiment, 0)),
                "mean_gini_rank": float(group["dataset_gini_rank"].mean()),
                "median_test_gini": float(group["test_gini"].median()),
                "mean_test_gini": float(group["test_gini"].mean()),
                "median_delta_gini_vs_raw": float(delta.median()),
                "mean_delta_gini_vs_raw": float(delta.mean()),
                "positive_delta_vs_raw_count": int((delta > 0).sum()),
                "positive_delta_vs_raw_share": float((delta > 0).mean()),
                "median_test_ks": float(group["test_ks"].median()),
                "median_test_auprc": float(group["test_auprc"].median()),
                "median_gini_gap": float(
                    group["gini_generalization_gap"].median()
                ),
                "median_logical_model_features": float(
                    group["logical_model_features"].median()
                ),
                "median_model_input_features": float(
                    group["model_input_features"].median()
                ),
                "median_generated_features": float(
                    pd.to_numeric(
                        group["generated_features"], errors="coerce"
                    ).median()
                ),
                "median_predictive_value_density": float(
                    pd.to_numeric(
                        group["predictive_value_density"], errors="coerce"
                    ).median()
                ),
                "median_varclus_compression_ratio": float(
                    pd.to_numeric(
                        group.get(
                            "varclus_compression_ratio",
                            pd.Series(index=group.index, dtype=float),
                        ),
                        errors="coerce",
                    ).median()
                ),
                "median_total_seconds": float(
                    group["experiment_total_seconds"].median()
                ),
            }
        )
    return pd.DataFrame(rows)


def markdown_summary(
    results: pd.DataFrame,
    aggregate_all: pd.DataFrame,
    aggregate_binary: pd.DataFrame,
    info: dict[str, Any],
) -> str:
    lines = [
        "# ACE generic-150 predictive benchmark",
        "",
        f"Generated: {info['timestamp_utc']}",
        f"Machine: {info.get('mac_cpu_brand') or info.get('platform')}",
        f"Logical cores: {info.get('logical_cores')}",
        f"RAM GB: {info.get('memory_gb')}",
        "",
        "1. RAW -> bounded shared tabular encoder -> default XGBoost.",
        "2. ACE FE -> same bounded shared tabular encoder -> default XGBoost.",
        "3. ACE FE -> ACE VarClus -> default XGBoost.",
        "",
        "No L1 selector is used. Train/test split and XGBoost predictive "
        "hyperparameters are identical across branches; only parallelism is "
        "set explicitly.",
        "",
        "Binary Gini is 2*AUC-1. For multiclass datasets the common ranking "
        "field is 2*(macro one-vs-rest AUC)-1. Binary-only aggregates are "
        "written separately for credit-scoring interpretation.",
        "",
    ]
    if not aggregate_all.empty:
        lines += [
            "## Aggregate - all classification datasets",
            "",
            "~~~text",
            aggregate_all.round(6).to_string(index=False),
            "~~~",
            "",
        ]
    if not aggregate_binary.empty:
        lines += [
            "## Aggregate - binary datasets only",
            "",
            "~~~text",
            aggregate_binary.round(6).to_string(index=False),
            "~~~",
            "",
        ]

    columns = [
        "openml_id",
        "dataset",
        "classes",
        "experiment",
        "raw_features",
        "generated_features",
        "logical_model_features",
        "model_input_features",
        "varclus_selected_features",
        "test_gini",
        "delta_test_gini_vs_raw",
        "predictive_value_density",
        "test_ks",
        "test_auprc",
        "business_semantic_coverage",
        "experiment_total_seconds",
        "status",
    ]
    available = [column for column in columns if column in results.columns]
    lines += [
        "## Dataset results",
        "",
        "~~~text",
        results.loc[:, available].round(6).to_string(index=False),
        "~~~",
        "",
    ]
    return "\n".join(lines)


def write_outputs(
    records: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    output_dir: Path,
    info: dict[str, Any],
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    enriched = enrich_against_raw(frame)

    enriched.to_csv(output_dir / "results.csv", index=False)
    enriched.to_json(
        output_dir / "results.json",
        orient="records",
        indent=2,
    )

    if feature_rows:
        (
            pd.DataFrame(feature_rows)
            .drop_duplicates(
                subset=["openml_id", "experiment", "feature"]
            )
            .to_csv(output_dir / "features.csv", index=False)
        )

    aggregate_all = aggregate_summary(enriched, binary_only=False)
    aggregate_binary = aggregate_summary(enriched, binary_only=True)
    aggregate_all.to_csv(output_dir / "aggregate.csv", index=False)
    aggregate_binary.to_csv(
        output_dir / "aggregate_binary.csv", index=False
    )
    (output_dir / "SUMMARY.md").write_text(
        markdown_summary(
            enriched,
            aggregate_all,
            aggregate_binary,
            info,
        ),
        encoding="utf-8",
    )
    return enriched


def _record_key(record: dict[str, Any]) -> tuple[int, str]:
    return int(record["openml_id"]), str(record["experiment"])


def _upsert(
    records: list[dict[str, Any]],
    record: dict[str, Any],
) -> None:
    key = _record_key(record)
    for index, existing in enumerate(records):
        if _record_key(existing) == key:
            records[index] = record
            return
    records.append(record)


def _load_resume(
    output_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    results_path = output_dir / "results.csv"
    features_path = output_dir / "features.csv"
    records = (
        pd.read_csv(results_path).to_dict(orient="records")
        if results_path.exists()
        else []
    )
    feature_rows = (
        pd.read_csv(features_path).to_dict(orient="records")
        if features_path.exists()
        else []
    )
    return records, feature_rows


def parse_ids(value: str | None) -> list[int]:
    if not value:
        return list(OPENML_GENERIC_150_IDS)
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_experiments(value: str) -> list[str]:
    if value == "all":
        return list(EXPERIMENTS)
    requested = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(EXPERIMENTS))
    if unknown:
        raise SystemExit(f"Unknown experiments: {unknown}")
    return requested


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RAW vs ACE FE vs ACE FE+VarClus on the fixed 150 OpenML datasets."
    )
    parser.add_argument("--ids", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--experiments", default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    ids = parse_ids(args.ids)
    if args.limit is not None:
        ids = ids[: int(args.limit)]
    experiments = parse_experiments(args.experiments)
    threads = int(
        os.environ.get("ACE_BENCH_THREADS", os.cpu_count() or 1)
    )

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or (
        Path(__file__).parent
        / "results"
        / f"generic150_predictive_{stamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    info = system_info()
    info.update(
        {
            "threads_requested": threads,
            "dataset_ids": ids,
            "experiments": experiments,
            "seed": int(args.seed),
            "test_size": float(args.test_size),
            "max_rows": args.max_rows,
        }
    )
    (output_dir / "system_info.json").write_text(
        json.dumps(info, indent=2, default=str),
        encoding="utf-8",
    )

    if args.resume:
        records, feature_rows = _load_resume(output_dir)
    else:
        records, feature_rows = [], []

    successful = {
        _record_key(record)
        for record in records
        if str(record.get("status")) == "ok"
    }

    for position, openml_id in enumerate(ids, start=1):
        missing = [
            experiment
            for experiment in experiments
            if (int(openml_id), experiment) not in successful
        ]
        if not missing:
            print(
                f"[{position}/{len(ids)}] OpenML {openml_id}: already complete",
                flush=True,
            )
            continue

        print(
            f"\n[{position}/{len(ids)}] OpenML {openml_id}",
            flush=True,
        )
        dataset_started = time.perf_counter()

        try:
            load_started = time.perf_counter()
            X, y_raw, dataset_name, load_mode = _load_openml_with_retry(
                int(openml_id)
            )
            load_seconds = time.perf_counter() - load_started
            profile = dataset_profile(X, y_raw)
            y = encode_target(y_raw)
            X, y = _stratified_cap(
                X,
                np.asarray(y, dtype=np.int32),
                max_rows=args.max_rows,
                seed=args.seed,
            )
            X_train, X_test, y_train, y_test = _split(
                X,
                y,
                test_size=args.test_size,
                seed=args.seed,
            )
            n_classes = int(np.unique(y).size)
            base = {
                "openml_id": int(openml_id),
                "dataset": dataset_name,
                "load_mode": load_mode,
                "load_seconds": float(load_seconds),
                "rows": int(len(X)),
                "rows_before_cap": int(profile["rows"]),
                "raw_features": int(X.shape[1]),
                "classes": n_classes,
                "categorical_features": int(
                    profile["categorical_features"]
                ),
                "missing_cells": int(profile["missing_cells"]),
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
            }
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            for experiment in missing:
                _upsert(
                    records,
                    {
                        "openml_id": int(openml_id),
                        "dataset": "",
                        "experiment": experiment,
                        "status": "source_error",
                        "error_stage": "load_or_split",
                        "error": error,
                        "traceback": traceback.format_exc(limit=5)[-4000:],
                    },
                )
            print(json.dumps({"status": "source_error", "error": error}, indent=2))
            write_outputs(records, feature_rows, output_dir, info)
            continue

        if "raw_xgb" in missing:
            try:
                record = _run_raw(
                    X_train,
                    X_test,
                    y_train,
                    y_test,
                    seed=args.seed,
                    threads=threads,
                    n_classes=n_classes,
                )
                record.update(base)
                record.update({"status": "ok", "error_stage": "", "error": ""})
                _upsert(records, record)
                successful.add((int(openml_id), "raw_xgb"))
                print(
                    json.dumps(
                        {
                            "experiment": "raw_xgb",
                            "test_gini": record["test_gini"],
                            "model_input_features": record[
                                "model_input_features"
                            ],
                            "seconds": record["experiment_total_seconds"],
                        },
                        indent=2,
                    ),
                    flush=True,
                )
            except Exception as exc:
                _upsert(
                    records,
                    {
                        **base,
                        "experiment": "raw_xgb",
                        "status": "error",
                        "error_stage": "raw_xgb",
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(limit=5)[-4000:],
                    },
                )

        need_ace = any(
            experiment in missing
            for experiment in ("ace_fe_xgb", "ace_fe_varclus_xgb")
        )
        engineer = None
        ace_train = None
        ace_test = None
        ace_meta = None

        if need_ace:
            try:
                engineer, ace_train, ace_test, ace_meta = _fit_ace(
                    X_train,
                    X_test,
                    y_train,
                )
                feature_rows.extend(
                    _feature_rows(
                        dataset_name,
                        int(openml_id),
                        engineer,
                    )
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                for experiment in ("ace_fe_xgb", "ace_fe_varclus_xgb"):
                    if experiment not in missing:
                        continue
                    _upsert(
                        records,
                        {
                            **base,
                            "experiment": experiment,
                            "status": "error",
                            "error_stage": "ace_feature_eng",
                            "error": error,
                            "traceback": traceback.format_exc(limit=5)[-4000:],
                        },
                    )

        if (
            "ace_fe_xgb" in missing
            and ace_meta is not None
            and ace_train is not None
            and ace_test is not None
        ):
            try:
                record = _run_ace_fe(
                    ace_train,
                    ace_test,
                    ace_meta,
                    y_train,
                    y_test,
                    seed=args.seed,
                    threads=threads,
                    n_classes=n_classes,
                )
                record.update(base)
                record.update({"status": "ok", "error_stage": "", "error": ""})
                _upsert(records, record)
                successful.add((int(openml_id), "ace_fe_xgb"))
                print(
                    json.dumps(
                        {
                            "experiment": "ace_fe_xgb",
                            "generated_features": record[
                                "generated_features"
                            ],
                            "business_semantic_coverage": record.get(
                                "business_semantic_coverage"
                            ),
                            "test_gini": record["test_gini"],
                            "model_input_features": record[
                                "model_input_features"
                            ],
                            "seconds": record["experiment_total_seconds"],
                        },
                        indent=2,
                    ),
                    flush=True,
                )
            except Exception as exc:
                _upsert(
                    records,
                    {
                        **base,
                        **ace_meta,
                        "experiment": "ace_fe_xgb",
                        "status": "error",
                        "error_stage": "ace_fe_xgb",
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(limit=5)[-4000:],
                    },
                )

        if (
            "ace_fe_varclus_xgb" in missing
            and ace_meta is not None
            and ace_train is not None
            and ace_test is not None
            and engineer is not None
        ):
            try:
                (
                    selected_train,
                    selected_test,
                    selected_names,
                    varclus_meta,
                ) = _fit_varclus(
                    ace_train,
                    ace_test,
                    y_train,
                    threads=threads,
                )
                feature_rows.extend(
                    _feature_rows(
                        dataset_name,
                        int(openml_id),
                        engineer,
                        selected_varclus=selected_names,
                    )
                )
                record = _run_ace_varclus(
                    selected_train,
                    selected_test,
                    ace_meta,
                    varclus_meta,
                    y_train,
                    y_test,
                    seed=args.seed,
                    threads=threads,
                    n_classes=n_classes,
                )
                record.update(base)
                record.update({"status": "ok", "error_stage": "", "error": ""})
                _upsert(records, record)
                successful.add(
                    (int(openml_id), "ace_fe_varclus_xgb")
                )
                print(
                    json.dumps(
                        {
                            "experiment": "ace_fe_varclus_xgb",
                            "generated_features": record[
                                "generated_features"
                            ],
                            "varclus_selected_features": record[
                                "varclus_selected_features"
                            ],
                            "test_gini": record["test_gini"],
                            "model_input_features": record[
                                "model_input_features"
                            ],
                            "seconds": record["experiment_total_seconds"],
                        },
                        indent=2,
                    ),
                    flush=True,
                )
            except Exception as exc:
                _upsert(
                    records,
                    {
                        **base,
                        **ace_meta,
                        "experiment": "ace_fe_varclus_xgb",
                        "status": "error",
                        "error_stage": "ace_varclus_xgb",
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(limit=5)[-4000:],
                    },
                )

        dataset_wall = time.perf_counter() - dataset_started
        for record in records:
            if int(record.get("openml_id", -1)) == int(openml_id):
                record["dataset_wall_seconds"] = float(dataset_wall)

        current = write_outputs(records, feature_rows, output_dir, info)
        subset = current.loc[current["openml_id"] == int(openml_id)]
        columns = [
            column
            for column in [
                "experiment",
                "test_gini",
                "delta_test_gini_vs_raw",
                "model_input_features",
                "status",
            ]
            if column in subset.columns
        ]
        print(subset.loc[:, columns].to_string(index=False), flush=True)

    final = write_outputs(records, feature_rows, output_dir, info)
    ok = int((final["status"] == "ok").sum()) if len(final) else 0
    expected = len(ids) * len(experiments)
    source_errors = int(
        (final["status"] == "source_error").sum()
    ) if len(final) else 0
    pipeline_errors = int(
        (final["status"] == "error").sum()
    ) if len(final) else 0

    print(
        f"\nCompleted experiment runs: {ok} / {expected}; "
        f"source errors: {source_errors}; pipeline errors: {pipeline_errors}",
        flush=True,
    )
    print(f"Results: {output_dir.resolve()}", flush=True)
    return 0 if pipeline_errors == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
