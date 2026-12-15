"""Simple internal robustness benchmark across 150 public OpenML datasets."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import openml
import pandas as pd
import truststore
from generic_150_datasets import OPENML_GENERIC_150_IDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from varclus_ace import VarClusACE

from ace_feature_eng import AceFeatureEngineer

truststore.inject_into_ssl()


def load_openml(
    openml_id: int,
) -> tuple[pd.DataFrame, pd.Series, str, str]:
    dataset = openml.datasets.get_dataset(
        openml_id,
        download_data=True,
        download_qualities=False,
    )
    target = dataset.default_target_attribute
    if not target:
        raise ValueError("dataset has no default target")

    dataframe_error: Exception | None = None
    try:
        X, y, _, _ = dataset.get_data(
            target=str(target),
            dataset_format="dataframe",
        )
        load_mode = "dataframe"
    except Exception as exc:
        dataframe_error = exc
        try:
            X, y, _, names = dataset.get_data(
                target=str(target),
                dataset_format="array",
            )
            X = pd.DataFrame(
                X,
                columns=[str(column) for column in names],
            )
            y = pd.Series(y)
            load_mode = "array-fallback"
        except Exception as array_exc:
            raise RuntimeError(
                "OpenML materialization failed in dataframe and array modes: "
                f"dataframe={dataframe_error}; array={array_exc}"
            ) from array_exc

    X = pd.DataFrame(X).reset_index(drop=True)
    X.columns = [str(column) for column in X.columns]
    y = pd.Series(y).reset_index(drop=True)
    valid = ~y.isna()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)
    return X, y, str(dataset.name), load_mode


def dataset_profile(X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    categorical = 0
    for _, series in X.items():
        dtype = series.dtype
        if (
            pd.api.types.is_object_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
        ):
            categorical += 1
    return {
        "rows": int(len(X)),
        "raw_features": int(X.shape[1]),
        "classes": int(y.nunique(dropna=True)),
        "categorical_features": int(categorical),
        "missing_cells": int(X.isna().sum().sum()),
    }


def encode_target(y: pd.Series) -> np.ndarray:
    values = y.astype("string").fillna("__MISSING_TARGET__")
    classes, encoded = np.unique(values.to_numpy(), return_inverse=True)
    if len(classes) < 2:
        raise ValueError("target has fewer than two classes")
    return encoded


def evaluate_selected_matrix(
    train: np.ndarray,
    test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
) -> dict[str, float | None]:
    train = np.asarray(train, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    if train.ndim != 2 or train.shape[1] == 0:
        raise RuntimeError("model evaluation requires at least one selected feature")
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise RuntimeError("selected model matrix contains non-finite values")

    model = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=seed,
    )
    model.fit(train, y_train)
    prediction = model.predict(test)
    balanced = float(balanced_accuracy_score(y_test, prediction))

    auc: float | None = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(test)
        classes = np.unique(y_train)
        try:
            if len(classes) == 2:
                auc = float(roc_auc_score(y_test, probabilities[:, 1]))
            else:
                auc = float(
                    roc_auc_score(
                        y_test,
                        probabilities,
                        multi_class="ovr",
                        average="macro",
                    )
                )
        except ValueError:
            auc = None
    return {
        "balanced_accuracy": balanced,
        "roc_auc": auc,
    }


def run_one(openml_id: int, seed: int) -> dict[str, Any]:
    record: dict[str, Any] = {
        "openml_id": int(openml_id),
        "status": "started",
        "error_stage": "",
        "error_type": "",
        "error": "",
    }
    total_started = time.perf_counter()
    stage = "load"

    try:
        started = time.perf_counter()
        X, y_raw, name, load_mode = load_openml(openml_id)
        record["load_seconds"] = time.perf_counter() - started
        record["name"] = name
        record["load_mode"] = load_mode
        record.update(dataset_profile(X, y_raw))

        y = encode_target(y_raw)
        if record["classes"] > 10:
            raise ValueError(
                f"target has {record['classes']} classes; classification cap is 10"
            )

        stage = "split"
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

        stage = "baseline_varclus_fit"
        baseline_selector = VarClusACE(random_state=seed)
        started = time.perf_counter()
        baseline_selector.fit(X_train, y_train)
        baseline_train = baseline_selector.transform(X_train)
        baseline_test = baseline_selector.transform(X_test)
        record["baseline_varclus_seconds"] = time.perf_counter() - started

        stage = "baseline_model"
        started = time.perf_counter()
        baseline_metrics = evaluate_selected_matrix(
            baseline_train,
            baseline_test,
            y_train,
            y_test,
            seed=seed,
        )
        record["baseline_model_seconds"] = time.perf_counter() - started
        record["baseline_balanced_accuracy"] = baseline_metrics[
            "balanced_accuracy"
        ]
        record["baseline_roc_auc"] = baseline_metrics["roc_auc"]
        record["baseline_selected_features"] = int(
            np.asarray(baseline_train).shape[1]
        )

        stage = "feature_eng_fit"
        fe = AceFeatureEngineer()
        started = time.perf_counter()
        fe.fit(X_train, y_train if record["classes"] == 2 else None)
        record["fe_fit_seconds"] = time.perf_counter() - started

        stage = "feature_eng_train_transform"
        started = time.perf_counter()
        fe_train = fe.transform(X_train)
        record["fe_train_transform_seconds"] = time.perf_counter() - started

        stage = "feature_eng_test_transform"
        started = time.perf_counter()
        fe_test = fe.transform(X_test)
        record["fe_test_transform_seconds"] = time.perf_counter() - started

        record["fe_total_seconds"] = (
            record["fe_fit_seconds"]
            + record["fe_train_transform_seconds"]
            + record["fe_test_transform_seconds"]
        )
        record["fe_backend"] = str(getattr(fe, "backend_", ""))
        record["fe_backend_reason"] = str(getattr(fe, "backend_reason_", ""))
        record["fe_generated_features"] = int(len(fe.generated_feature_names_))
        record["fe_total_features_after_fe"] = int(
            record["raw_features"] + record["fe_generated_features"]
        )
        record["fe_discovery_seconds"] = float(record["fe_fit_seconds"])
        record["fe_materialization_seconds"] = float(
            record["fe_train_transform_seconds"]
            + record["fe_test_transform_seconds"]
        )
        derived_cells = int(
            record["rows"] * record["fe_generated_features"]
        )
        record["fe_derived_cells"] = derived_cells
        record["fe_derived_cells_per_second"] = float(
            derived_cells / max(record["fe_materialization_seconds"], 1e-12)
        )

        if record["fe_backend"] != "rust":
            raise RuntimeError(
                "ace-featureEng did not stay on Rust backend: "
                + record["fe_backend_reason"]
            )

        fe_train = pd.DataFrame(fe_train).reset_index(drop=True)
        fe_test = pd.DataFrame(fe_test).reset_index(drop=True)
        fe_train.columns = [str(column) for column in fe_train.columns]
        fe_test.columns = [str(column) for column in fe_test.columns]

        if fe_train.shape[1] == 0:
            raise RuntimeError("ace-featureEng produced zero columns")

        stage = "varclus_fit"
        selector = VarClusACE()
        started = time.perf_counter()
        selector.fit(fe_train, y_train)
        record["varclus_fit_seconds"] = time.perf_counter() - started

        stage = "varclus_train_transform"
        started = time.perf_counter()
        selected_train = selector.transform(fe_train)
        record["varclus_train_transform_seconds"] = time.perf_counter() - started

        stage = "varclus_test_transform"
        started = time.perf_counter()
        selected_test = selector.transform(fe_test)
        record["varclus_test_transform_seconds"] = time.perf_counter() - started

        record["varclus_total_seconds"] = (
            record["varclus_fit_seconds"]
            + record["varclus_train_transform_seconds"]
            + record["varclus_test_transform_seconds"]
        )
        record["varclus_backend"] = str(getattr(selector, "backend_", ""))
        record["varclus_backend_reason"] = str(
            getattr(selector, "backend_reason_", "")
        )
        record["varclus_selected_features"] = int(
            len(selector.selected_feature_indices_)
        )
        record["varclus_output_columns"] = int(np.asarray(selected_train).shape[1])
        clusters = list(getattr(selector.cluster_model_, "clusters", []))
        record["varclus_clusters"] = int(len(clusters))
        record["varclus_cluster_sizes"] = [
            [int(cluster_id), int(len(cluster))]
            for cluster_id, cluster in enumerate(clusters)
        ]

        if len(selected_train) != len(X_train) or len(selected_test) != len(X_test):
            raise RuntimeError("row-count drift after transform")

        stage = "pipeline_model"
        started = time.perf_counter()
        pipeline_metrics = evaluate_selected_matrix(
            selected_train,
            selected_test,
            y_train,
            y_test,
            seed=seed,
        )
        record["pipeline_model_seconds"] = time.perf_counter() - started
        record["pipeline_balanced_accuracy"] = pipeline_metrics[
            "balanced_accuracy"
        ]
        record["pipeline_roc_auc"] = pipeline_metrics["roc_auc"]
        record["balanced_accuracy_delta"] = float(
            record["pipeline_balanced_accuracy"]
            - record["baseline_balanced_accuracy"]
        )
        if (
            record["pipeline_roc_auc"] is not None
            and record["baseline_roc_auc"] is not None
        ):
            record["roc_auc_delta"] = float(
                record["pipeline_roc_auc"] - record["baseline_roc_auc"]
            )
        else:
            record["roc_auc_delta"] = None

        record["pipeline_seconds"] = (
            record["fe_total_seconds"]
            + record["varclus_total_seconds"]
            + record["pipeline_model_seconds"]
        )
        record["status"] = "ok"

    except Exception as exc:
        record["status"] = "source_error" if stage == "load" else "error"
        record["error_stage"] = stage
        record["error_type"] = type(exc).__name__
        record["error"] = str(exc)
        record["traceback"] = traceback.format_exc(limit=4)[-3000:]

    record["wall_seconds"] = time.perf_counter() - total_started
    return record


def write_outputs(records: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    frame.to_csv(output_dir / "datasets.csv", index=False)

    ok = frame.loc[frame["status"] == "ok"] if not frame.empty else frame
    source_errors = (
        frame.loc[frame["status"] == "source_error"]
        if not frame.empty
        else frame
    )
    library_errors = (
        frame.loc[frame["status"] == "error"]
        if not frame.empty
        else frame
    )
    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "attempted": int(len(frame)),
        "ok": int(len(ok)),
        "source_errors": int(len(source_errors)),
        "library_errors": int(len(library_errors)),
        "median_fe_seconds": (
            float(ok["fe_total_seconds"].median())
            if len(ok) and "fe_total_seconds" in ok else None
        ),
        "median_fe_generated_features": (
            float(ok["fe_generated_features"].median())
            if len(ok) and "fe_generated_features" in ok else None
        ),
        "median_fe_discovery_seconds": (
            float(ok["fe_discovery_seconds"].median())
            if len(ok) and "fe_discovery_seconds" in ok else None
        ),
        "median_fe_materialization_seconds": (
            float(ok["fe_materialization_seconds"].median())
            if len(ok) and "fe_materialization_seconds" in ok else None
        ),
        "median_fe_derived_cells_per_second": (
            float(ok["fe_derived_cells_per_second"].median())
            if len(ok) and "fe_derived_cells_per_second" in ok else None
        ),
        "median_varclus_seconds": (
            float(ok["varclus_total_seconds"].median())
            if len(ok) and "varclus_total_seconds" in ok else None
        ),
        "median_pipeline_seconds": (
            float(ok["pipeline_seconds"].median())
            if len(ok) and "pipeline_seconds" in ok else None
        ),
        "median_balanced_accuracy_delta": (
            float(ok["balanced_accuracy_delta"].median())
            if len(ok) and "balanced_accuracy_delta" in ok else None
        ),
        "median_roc_auc_delta": (
            float(ok["roc_auc_delta"].dropna().median())
            if len(ok) and "roc_auc_delta" in ok
            and ok["roc_auc_delta"].notna().any() else None
        ),
        "quality_win_rate": (
            float(
                (
                    ok["balanced_accuracy_delta"].fillna(-1.0) > 0.0
                ).mean()
            )
            if len(ok) and "balanced_accuracy_delta" in ok else None
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


def parse_ids(value: str | None) -> list[int]:
    if not value:
        return list(OPENML_GENERIC_150_IDS)
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", default=None, help="comma-separated OpenML IDs")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    ids = parse_ids(args.ids)
    if args.limit is not None:
        ids = ids[: args.limit]

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = Path(args.output_dir or f"benchmarks/results/generic150_{stamp}")

    records: list[dict[str, Any]] = []
    for position, openml_id in enumerate(ids, start=1):
        print(f"[{position}/{len(ids)}] OpenML {openml_id}", flush=True)
        record = run_one(openml_id, args.seed)
        records.append(record)
        print(
            json.dumps(
                {
                    "openml_id": record.get("openml_id"),
                    "name": record.get("name"),
                    "rows": record.get("rows"),
                    "raw_features": record.get("raw_features"),
                    "classes": record.get("classes"),
                    "derived_features": record.get("fe_generated_features"),
                    "total_features_after_fe": record.get("fe_total_features_after_fe"),
                    "fe_discovery_seconds": record.get("fe_discovery_seconds"),
                    "fe_materialization_seconds": record.get("fe_materialization_seconds"),
                    "fe_total_seconds": record.get("fe_total_seconds"),
                    "derived_cells_per_second": record.get("fe_derived_cells_per_second"),
                    "varclus_seconds": record.get("varclus_total_seconds"),
                    "varclus_selected_features": record.get("varclus_selected_features"),
                    "varclus_clusters": record.get("varclus_clusters"),
                    "varclus_cluster_sizes": record.get("varclus_cluster_sizes"),
                    "baseline_balanced_accuracy": record.get("baseline_balanced_accuracy"),
                    "pipeline_balanced_accuracy": record.get("pipeline_balanced_accuracy"),
                    "balanced_accuracy_delta": record.get("balanced_accuracy_delta"),
                    "baseline_roc_auc": record.get("baseline_roc_auc"),
                    "pipeline_roc_auc": record.get("pipeline_roc_auc"),
                    "roc_auc_delta": record.get("roc_auc_delta"),
                    "status": record.get("status"),
                    "error_stage": record.get("error_stage"),
                    "error": record.get("error"),
                },
                default=str,
                indent=2,
            ),
            flush=True,
        )
        write_outputs(records, output_dir)

    ok = sum(record["status"] == "ok" for record in records)
    source_errors = sum(
        record["status"] == "source_error"
        for record in records
    )
    library_errors = sum(
        record["status"] == "error"
        for record in records
    )
    print(
        f"Completed datasets: {ok} / {len(records)}; "
        f"source errors: {source_errors}; "
        f"ACE errors: {library_errors}",
        flush=True,
    )
    print(f"Results: {output_dir}", flush=True)
    return 0 if library_errors == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
