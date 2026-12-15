from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import truststore
from feature_engine.creation import DecisionTreeFeatures
from risk_datasets import DATASETS_BY_KEY, RISK_DATASETS, RiskDataset
from risk_suite import encode_binary_target, load_dataset
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from varclus_ace import VarClusACE
from xgboost import XGBClassifier

from ace_feature_eng import AceFeatureEngineer

truststore.inject_into_ssl()

EXPERIMENTS = ("feature_engine_l1_xgb", "featuretools_l1_xgb", "ace_fe_varclus_xgb")
DEFAULT_L1_FIT_LIMIT = 100_000
DEFAULT_FEATURE_ENGINE_FIT_LIMIT = 50_000


def _safe_sysctl(name: str) -> str | None:
    try:
        return subprocess.check_output(["sysctl", "-n", name], text=True, stderr=subprocess.DEVNULL).strip()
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
        "featuretools_worker_python": os.environ.get("FEATURETOOLS_PYTHON"),
    }


def _retry_openml_cache(spec: RiskDataset):
    try:
        return load_dataset(spec)
    except Exception as first:
        cache_file = Path.home() / ".openml" / "org" / "openml" / "www" / "datasets" / str(spec.openml_id) / f"dataset_{spec.openml_id}.pq"
        if cache_file.exists():
            try:
                cache_file.unlink()
            except OSError as unlink_error:
                raise first from unlink_error
            return load_dataset(spec)
        raise


def _stratified_indices(y: np.ndarray, limit: int, seed: int) -> np.ndarray:
    if len(y) <= limit:
        return np.arange(len(y), dtype=np.int64)
    idx = np.arange(len(y), dtype=np.int64)
    keep, _ = train_test_split(idx, train_size=limit, stratify=y, random_state=seed)
    return np.sort(keep).astype(np.int64)


def _replace_inf_with_nan(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(frame).copy(deep=False)
    numeric = result.select_dtypes(include=[np.number]).columns
    if len(numeric):
        result = result.copy()
        result.loc[:, numeric] = result.loc[:, numeric].replace([np.inf, -np.inf], np.nan)
    return result


def _fit_shared_encoder(train: pd.DataFrame, test: pd.DataFrame):
    train = _replace_inf_with_nan(train)
    test = _replace_inf_with_nan(test)
    numeric = [c for c in train.columns if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c])]
    categorical = [c for c in train.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler(with_mean=False)),
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]), categorical))
    encoder = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=1.0)
    started = time.perf_counter()
    X_train = encoder.fit_transform(train)
    X_test = encoder.transform(test)
    seconds = time.perf_counter() - started
    if not sparse.issparse(X_train):
        X_train = sparse.csr_matrix(np.asarray(X_train, dtype=np.float64))
        X_test = sparse.csr_matrix(np.asarray(X_test, dtype=np.float64))
    else:
        X_train = X_train.tocsr()
        X_test = X_test.tocsr()
    return X_train, X_test, [str(x) for x in encoder.get_feature_names_out()], seconds


def _lasso_select(X_train, X_test, y_train, names, *, seed: int, fit_limit: int):
    fit_idx = _stratified_indices(y_train, fit_limit, seed)
    model = LogisticRegression(solver="saga", l1_ratio=1.0, C=1.0, max_iter=500, random_state=seed)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train[fit_idx], y_train[fit_idx])
    seconds = time.perf_counter() - started
    coef = np.abs(np.asarray(model.coef_)).max(axis=0)
    mask = coef > 1e-10
    if not np.any(mask):
        mask[int(np.argmax(coef))] = True
    selected_idx = np.flatnonzero(mask)
    selected_names = [names[int(i)] for i in selected_idx]
    return X_train[:, selected_idx], X_test[:, selected_idx], selected_names, {
        "selector": "logistic_l1_saga",
        "selector_fit_rows": int(len(fit_idx)),
        "selector_input_features": int(X_train.shape[1]),
        "selector_selected_features": int(len(selected_idx)),
        "selector_compression_ratio": float(len(selected_idx) / max(X_train.shape[1], 1)),
        "selector_seconds": float(seconds),
        "selector_convergence_warning": any(issubclass(w.category, ConvergenceWarning) for w in caught),
        "selector_n_iter": int(np.max(model.n_iter_)),
    }


def _metrics(y, p):
    auc = float(roc_auc_score(y, p))
    fpr, tpr, _ = roc_curve(y, p)
    return {
        "auc": auc,
        "gini": float(2.0 * auc - 1.0),
        "ks": float(np.max(np.abs(tpr - fpr))),
        "auprc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
    }


def _fit_xgb(X_train, X_test, y_train, y_test, *, seed: int, threads: int):
    model = XGBClassifier(n_jobs=threads, random_state=seed)
    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    train_m = _metrics(y_train, model.predict_proba(X_train)[:, 1])
    test_m = _metrics(y_test, model.predict_proba(X_test)[:, 1])
    out = {"xgb_fit_seconds": float(fit_seconds), "xgb_model_params": json.dumps(model.get_params(), default=str, sort_keys=True)}
    out.update({f"train_{k}": v for k, v in train_m.items()})
    out.update({f"test_{k}": v for k, v in test_m.items()})
    out["gini_generalization_gap"] = float(train_m["gini"] - test_m["gini"])
    out["auprc_generalization_gap"] = float(train_m["auprc"] - test_m["auprc"])
    return out


def _feature_engine_generate(X_train, X_test, y_train, *, seed: int, fit_limit: int):
    train = _replace_inf_with_nan(X_train.copy())
    test = _replace_inf_with_nan(X_test.copy())
    numeric = [c for c in train.columns if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c])]
    if not numeric:
        return train, test, {"generator": "feature_engine.DecisionTreeFeatures", "generator_seconds": 0.0, "generator_fit_rows": 0, "generated_features": 0, "generator_note": "no numeric variables"}
    medians = train.loc[:, numeric].median(numeric_only=True)
    train.loc[:, numeric] = train.loc[:, numeric].fillna(medians).fillna(0.0)
    test.loc[:, numeric] = test.loc[:, numeric].fillna(medians).fillna(0.0)
    fit_idx = _stratified_indices(y_train, fit_limit, seed)
    transformer = DecisionTreeFeatures(variables=numeric, features_to_combine=1, regression=False)
    started = time.perf_counter()
    transformer.fit(train.iloc[fit_idx], y_train[fit_idx])
    train_out = transformer.transform(train)
    test_out = transformer.transform(test)
    return train_out, test_out, {
        "generator": "feature_engine.DecisionTreeFeatures",
        "generator_seconds": float(time.perf_counter() - started),
        "generator_fit_rows": int(len(fit_idx)),
        "generated_features": int(train_out.shape[1] - train.shape[1]),
        "generator_note": "Default internals; features_to_combine=1 and regression=False are the finite binary-classification benchmark constraints.",
    }


def _featuretools_generate(X_train, X_test):
    worker_python = os.environ.get("FEATURETOOLS_PYTHON")
    if not worker_python:
        raise RuntimeError(
            "FEATURETOOLS_PYTHON is not configured. "
            "Run through run_three_way_risk_benchmark_mac.sh."
        )
    worker = Path(__file__).with_name("featuretools_worker.py")
    if not worker.exists():
        raise FileNotFoundError(worker)

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ace_featuretools_") as tmp:
        tmp_path = Path(tmp)
        train_path = tmp_path / "train.csv"
        test_path = tmp_path / "test.csv"
        train_out = tmp_path / "train_features.csv"
        test_out = tmp_path / "test_features.csv"
        metadata_path = tmp_path / "metadata.json"

        _replace_inf_with_nan(X_train).to_csv(train_path, index=False)
        _replace_inf_with_nan(X_test).to_csv(test_path, index=False)

        command = [
            worker_python,
            str(worker),
            "--train",
            str(train_path),
            "--test",
            str(test_path),
            "--train-out",
            str(train_out),
            "--test-out",
            str(test_out),
            "--metadata",
            str(metadata_path),
        ]
        completed = subprocess.run(
            command,
            text=True,
            capture_output=True,
            check=False,
            env=os.environ.copy(),
        )
        if completed.returncode != 0:
            details = "\n".join(
                part for part in [completed.stdout.strip(), completed.stderr.strip()]
                if part
            )
            raise RuntimeError(
                f"Featuretools worker failed with exit code "
                f"{completed.returncode}:\n{details}"
            )

        train_matrix = pd.read_csv(train_out, low_memory=False)
        test_matrix = pd.read_csv(test_out, low_memory=False)
        metadata = json.loads(metadata_path.read_text())

    seconds = time.perf_counter() - started
    metadata.update(
        {
            "generator": "featuretools.dfs",
            "generator_seconds": float(seconds),
            "generator_fit_rows": int(len(X_train)),
            "generated_features": int(
                max(0, train_matrix.shape[1] - X_train.shape[1])
            ),
            "generator_note": (
                "Featuretools 1.31.0 runs in an isolated supported "
                "Python 3.12 / pandas 2.2 worker; DFS defaults; n_jobs=1; "
                "temporary CSV is used only for cross-Python IPC."
            ),
        }
    )
    return train_matrix, test_matrix, metadata

def _ace_varclus_generate(X_train, X_test, y_train):
    fe = AceFeatureEngineer()
    started = time.perf_counter()
    fe.fit(X_train, y_train)
    fe_train = fe.transform(X_train)
    fe_test = fe.transform(X_test)
    fe_seconds = time.perf_counter() - started
    selector = VarClusACE()
    started = time.perf_counter()
    selector.fit(fe_train, y_train)
    selected_train = selector.transform(fe_train)
    selected_test = selector.transform(fe_test)
    varclus_seconds = time.perf_counter() - started
    names = [str(x) for x in selector.get_feature_names_out()]
    input_width = int(pd.DataFrame(fe_train).shape[1])
    return selected_train, selected_test, names, {
        "generator": "ace-featureEng + ace-varclus",
        "generator_seconds": float(fe_seconds + varclus_seconds),
        "ace_feature_eng_seconds": float(fe_seconds),
        "ace_varclus_seconds": float(varclus_seconds),
        "generated_features": int(len(fe.generated_feature_names_)),
        "features_after_ace_fe": input_width,
        "varclus_clusters": int(len(selector.cluster_model_.clusters)),
        "selector": "ace-varclus",
        "selector_input_features": input_width,
        "selector_selected_features": int(len(names)),
        "selector_compression_ratio": float(len(names) / max(input_width, 1)),
        "selector_seconds": float(varclus_seconds),
        "structure_summary": json.dumps(selector.structure_summary(), default=str, sort_keys=True),
    }


def _run_l1_experiment(experiment, train, test, y_train, y_test, metadata, *, seed, threads, l1_fit_limit):
    total_started = time.perf_counter()
    X_train, X_test, names, encode_seconds = _fit_shared_encoder(train, test)
    X_train, X_test, selected, selector_meta = _lasso_select(X_train, X_test, y_train, names, seed=seed, fit_limit=l1_fit_limit)
    model_meta = _fit_xgb(X_train, X_test, y_train, y_test, seed=seed, threads=threads)
    return {
        "experiment": experiment,
        **metadata,
        **selector_meta,
        **model_meta,
        "model_input_features": int(X_train.shape[1]),
        "model_encoder_seconds": float(encode_seconds),
        "experiment_total_seconds": float(time.perf_counter() - total_started + metadata.get("generator_seconds", 0.0)),
    }, selected


def benchmark_dataset(spec, *, experiments, seed, test_size, threads, l1_fit_limit, feature_engine_fit_limit):
    X, y_raw, target, download_seconds = _retry_openml_cache(spec)
    y, positive = encode_binary_target(y_raw, spec.positive_label)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = np.asarray(y_train, dtype=np.int8)
    y_test = np.asarray(y_test, dtype=np.int8)
    base = {**asdict(spec), "target": target, "positive_label_resolved": str(positive), "rows": int(len(X)), "raw_features": int(X.shape[1]), "event_rate": float(np.mean(y)), "download_seconds": float(download_seconds), "train_rows": int(len(X_train)), "test_rows": int(len(X_test))}
    records, feature_rows = [], []

    for experiment in experiments:
        print(f"  - {experiment}", flush=True)
        try:
            if experiment == "feature_engine_l1_xgb":
                tr, te, meta = _feature_engine_generate(X_train, X_test, y_train, seed=seed, fit_limit=feature_engine_fit_limit)
                record, selected = _run_l1_experiment(experiment, tr, te, y_train, y_test, meta, seed=seed, threads=threads, l1_fit_limit=l1_fit_limit)
            elif experiment == "featuretools_l1_xgb":
                tr, te, meta = _featuretools_generate(X_train, X_test)
                record, selected = _run_l1_experiment(experiment, tr, te, y_train, y_test, meta, seed=seed, threads=threads, l1_fit_limit=l1_fit_limit)
            else:
                tr, te, selected, meta = _ace_varclus_generate(X_train, X_test, y_train)
                model_meta = _fit_xgb(tr, te, y_train, y_test, seed=seed, threads=threads)
                record = {"experiment": experiment, **meta, **model_meta, "model_input_features": int(np.asarray(tr).shape[1]), "model_encoder_seconds": 0.0, "experiment_total_seconds": float(meta["generator_seconds"] + model_meta["xgb_fit_seconds"])}

            record.update(base)
            record.update({"status": "ok", "error": ""})
            records.append(record)
            feature_rows.extend({"dataset": spec.key, "openml_id": spec.openml_id, "experiment": experiment, "feature": str(name), "selected_for_model": True} for name in selected)
            print(json.dumps({"status": "ok", "selected": record.get("model_input_features"), "test_gini": record.get("test_gini"), "test_ks": record.get("test_ks"), "test_auprc": record.get("test_auprc"), "gap": record.get("gini_generalization_gap"), "seconds": record.get("experiment_total_seconds")}, indent=2), flush=True)
        except Exception as exc:
            records.append({**base, "experiment": experiment, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}, indent=2), flush=True)
    return records, feature_rows


def aggregate_summary(results):
    ok = results.loc[results["status"] == "ok"].copy()
    if ok.empty:
        return pd.DataFrame()
    pivot = ok.pivot_table(index="key", columns="experiment", values="test_gini", aggfunc="first")
    ranks = pivot.rank(axis=1, ascending=False, method="average").stack().rename("dataset_gini_rank").reset_index()
    ok = ok.merge(ranks, on=["key", "experiment"], how="left")
    winner_idx = ok.groupby("key")["test_gini"].idxmax()
    winners = ok.loc[winner_idx, "experiment"].value_counts().to_dict()
    rows = []
    for experiment, group in ok.groupby("experiment", sort=False):
        g = group["test_gini"].dropna()
        rows.append({
            "experiment": experiment,
            "completed_datasets": int(len(group)),
            "gini_wins": int(winners.get(experiment, 0)),
            "mean_gini_rank": float(group["dataset_gini_rank"].mean()),
            "median_test_gini": float(g.median()),
            "mean_test_gini": float(g.mean()),
            "q25_test_gini": float(g.quantile(0.25)),
            "median_test_ks": float(group["test_ks"].median()),
            "median_test_auprc": float(group["test_auprc"].median()),
            "median_test_log_loss": float(group["test_log_loss"].median()),
            "median_test_brier": float(group["test_brier"].median()),
            "median_gini_gap": float(group["gini_generalization_gap"].median()),
            "median_model_features": float(group["model_input_features"].median()),
            "median_total_seconds": float(group["experiment_total_seconds"].median()),
        })
    return pd.DataFrame(rows).sort_values(["mean_gini_rank", "median_test_gini"], ascending=[True, False])


def markdown_summary(results, aggregate, info):
    lines = [
        "# Three-way risk feature-engineering benchmark", "",
        f"Generated: {info['timestamp_utc']}",
        f"Machine: {info.get('mac_cpu_brand') or info.get('platform')}",
        f"Logical cores: {info.get('logical_cores')}",
        f"RAM GB: {info.get('memory_gb')}", "",
        "1. Feature-engine DecisionTreeFeatures -> L1 logistic selector -> default XGBoost.",
        "2. Featuretools default DFS -> L1 logistic selector -> default XGBoost.",
        "3. ace-featureEng -> ace-varclus -> default XGBoost.", "",
        "Only execution parallelism is changed for XGBoost/Featuretools; predictive XGBoost hyperparameters remain at defaults.", "",
    ]
    if not aggregate.empty:
        lines += ["## Aggregate comparison", "", "~~~text", aggregate.round(5).to_string(index=False), "~~~", ""]
    cols = ["key", "experiment", "raw_features", "generated_features", "model_input_features", "test_gini", "test_ks", "test_auprc", "gini_generalization_gap", "experiment_total_seconds", "status"]
    available = [c for c in cols if c in results.columns]
    lines += ["## Dataset results", "", "~~~text", results.loc[:, available].round(5).to_string(index=False), "~~~", ""]
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description="Three-way feature engineering benchmark on public risk datasets.")
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--experiments", default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--l1-fit-limit", type=int, default=DEFAULT_L1_FIT_LIMIT)
    parser.add_argument("--feature-engine-fit-limit", type=int, default=DEFAULT_FEATURE_ENGINE_FIT_LIMIT)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    threads = int(os.environ.get("ACE_BENCH_THREADS", os.cpu_count() or 1))
    keys = [d.key for d in RISK_DATASETS]
    if args.datasets != "all":
        requested = [x.strip() for x in args.datasets.split(",") if x.strip()]
        unknown = sorted(set(requested) - set(DATASETS_BY_KEY))
        if unknown:
            raise SystemExit(f"Unknown datasets: {unknown}")
        keys = requested

    experiments = list(EXPERIMENTS)
    if args.experiments != "all":
        requested_experiments = [
            x.strip() for x in args.experiments.split(",") if x.strip()
        ]
        unknown_experiments = sorted(set(requested_experiments) - set(EXPERIMENTS))
        if unknown_experiments:
            raise SystemExit(f"Unknown experiments: {unknown_experiments}")
        experiments = requested_experiments

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or (Path(__file__).parent / "results" / f"three_way_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    info = system_info()
    info["threads_requested"] = threads
    (output_dir / "system_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=2, default=str), flush=True)

    all_records, all_features = [], []
    for pos, key in enumerate(keys, 1):
        spec = DATASETS_BY_KEY[key]
        print(f"\n[{pos}/{len(keys)}] {spec.label} (OpenML {spec.openml_id})", flush=True)
        try:
            records, feature_rows = benchmark_dataset(
                spec,
                experiments=experiments,
                seed=args.seed,
                test_size=args.test_size,
                threads=threads,
                l1_fit_limit=args.l1_fit_limit,
                feature_engine_fit_limit=args.feature_engine_fit_limit,
            )
        except Exception as exc:
            records = [{**asdict(spec), "experiment": experiment, "status": "error", "error": f"{type(exc).__name__}: {exc}"} for experiment in experiments]
            feature_rows = []
        all_records.extend(records)
        all_features.extend(feature_rows)
        pd.DataFrame(all_records).to_csv(output_dir / "results.csv", index=False)
        if all_features:
            pd.DataFrame(all_features).to_csv(output_dir / "selected_features.csv", index=False)

    results = pd.DataFrame(all_records)
    aggregate = aggregate_summary(results)
    results.to_csv(output_dir / "results.csv", index=False)
    results.to_json(output_dir / "results.json", orient="records", indent=2)
    aggregate.to_csv(output_dir / "aggregate.csv", index=False)
    if all_features:
        pd.DataFrame(all_features).to_csv(output_dir / "selected_features.csv", index=False)
    summary = markdown_summary(results, aggregate, info)
    (output_dir / "SUMMARY.md").write_text(summary)
    print("\n" + summary, flush=True)
    print(f"Results: {output_dir.resolve()}", flush=True)

    expected = len(keys) * len(experiments)
    ok = int((results["status"] == "ok").sum())
    if ok < expected:
        print(f"WARNING: {ok} / {expected} experiment runs completed.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
