from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from risk_datasets import DATASETS_BY_KEY, RISK_DATASETS
from risk_suite import encode_binary_target
from sklearn.model_selection import train_test_split
from three_way_risk_benchmark import (
    DEFAULT_L1_FIT_LIMIT,
    _fit_shared_encoder,
    _fit_xgb,
    _lasso_select,
    _retry_openml_cache,
    system_info,
)
from varclus_ace import VarClusACE

from ace_feature_eng import AceFeatureEngineer

EXPERIMENTS = (
    "raw_xgb",
    "ace_fe_xgb",
    "ace_fe_l1_xgb",
    "ace_fe_varclus_xgb",
)


def _ace_feature_engineer(effort: str) -> AceFeatureEngineer:
    if effort == "auto":
        return AceFeatureEngineer()
    return AceFeatureEngineer(effort=effort)


def _fit_ace_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    *,
    effort: str,
):
    fe = _ace_feature_engineer(effort)
    started = time.perf_counter()
    fe.fit(X_train, y_train)
    fe_train = fe.transform(X_train)
    fe_test = fe.transform(X_test)
    seconds = time.perf_counter() - started
    business = dict(getattr(fe, "business_semantics_", {}) or {})
    family_counts: dict[str, int] = {}
    for spec in getattr(fe, "feature_specs_", []):
        family = str(spec.get("family", "unknown"))
        family_counts[family] = family_counts.get(family, 0) + 1

    return fe, fe_train, fe_test, {
        "ace_feature_eng_seconds": float(seconds),
        "generated_features": int(len(getattr(fe, "generated_feature_names_", []))),
        "features_after_ace_fe": int(pd.DataFrame(fe_train).shape[1]),
        "ace_effort_requested": effort,
        "ace_backend": getattr(fe, "backend_", None),
        "ace_backend_reason": getattr(fe, "backend_reason_", None),
        "business_semantic_coverage": business.get("coverage"),
        "business_recognized_columns": business.get("recognized_columns"),
        "business_planned_features": business.get("planned_business_features"),
        "business_planned_relations": json.dumps(
            business.get("planned_business_relations", []),
            default=str,
        ),
        "selected_feature_family_counts": json.dumps(
            family_counts,
            sort_keys=True,
        ),
    }


def _run_encoded_xgb(
    experiment: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    threads: int,
    shared_seconds: float = 0.0,
    metadata: dict[str, Any] | None = None,
):
    Xtr, Xte, names, encode_seconds = _fit_shared_encoder(train, test)
    model = _fit_xgb(Xtr, Xte, y_train, y_test, seed=seed, threads=threads)
    record = {
        "experiment": experiment,
        **(metadata or {}),
        **model,
        "selector": "none",
        "model_input_features": int(Xtr.shape[1]),
        "model_encoder_seconds": float(encode_seconds),
        "experiment_total_seconds": float(shared_seconds + encode_seconds + model["xgb_fit_seconds"]),
    }
    return record, names


def _run_ace_l1(
    fe_train: pd.DataFrame,
    fe_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    threads: int,
    l1_fit_limit: int,
    fe_meta: dict[str, Any],
):
    Xtr, Xte, names, encode_seconds = _fit_shared_encoder(fe_train, fe_test)
    Xtr, Xte, selected, selector_meta = _lasso_select(
        Xtr,
        Xte,
        y_train,
        names,
        seed=seed,
        fit_limit=l1_fit_limit,
    )
    model = _fit_xgb(Xtr, Xte, y_train, y_test, seed=seed, threads=threads)
    record = {
        "experiment": "ace_fe_l1_xgb",
        **fe_meta,
        **selector_meta,
        **model,
        "model_input_features": int(Xtr.shape[1]),
        "model_encoder_seconds": float(encode_seconds),
        "experiment_total_seconds": float(
            fe_meta["ace_feature_eng_seconds"]
            + encode_seconds
            + selector_meta["selector_seconds"]
            + model["xgb_fit_seconds"]
        ),
    }
    return record, selected


def _run_ace_varclus(
    fe_train: pd.DataFrame,
    fe_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    threads: int,
    fe_meta: dict[str, Any],
):
    selector = VarClusACE()
    started = time.perf_counter()
    selector.fit(fe_train, y_train)
    Xtr = selector.transform(fe_train)
    Xte = selector.transform(fe_test)
    varclus_seconds = time.perf_counter() - started
    selected = [str(x) for x in selector.get_feature_names_out()]
    model = _fit_xgb(Xtr, Xte, y_train, y_test, seed=seed, threads=threads)
    structure = selector.structure_summary()
    record = {
        "experiment": "ace_fe_varclus_xgb",
        **fe_meta,
        **model,
        "selector": "ace-varclus",
        "selector_input_features": int(pd.DataFrame(fe_train).shape[1]),
        "selector_selected_features": int(len(selected)),
        "selector_compression_ratio": float(
            len(selected) / max(pd.DataFrame(fe_train).shape[1], 1)
        ),
        "selector_seconds": float(varclus_seconds),
        "ace_varclus_seconds": float(varclus_seconds),
        "varclus_clusters": int(len(selector.cluster_model_.clusters)),
        "structure_summary": json.dumps(structure, default=str, sort_keys=True),
        "model_input_features": int(Xtr.shape[1]),
        "model_encoder_seconds": 0.0,
        "experiment_total_seconds": float(
            fe_meta["ace_feature_eng_seconds"]
            + varclus_seconds
            + model["xgb_fit_seconds"]
        ),
    }
    return record, selected


def benchmark_dataset(
    spec,
    *,
    seed: int,
    test_size: float,
    threads: int,
    l1_fit_limit: int,
    ace_effort: str,
):
    X, y_raw, target, download_seconds = _retry_openml_cache(spec)
    y, positive = encode_binary_target(y_raw, spec.positive_label)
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

    base = {
        **asdict(spec),
        "target": target,
        "positive_label_resolved": str(positive),
        "rows": int(len(X)),
        "raw_features": int(X.shape[1]),
        "event_rate": float(np.mean(y)),
        "download_seconds": float(download_seconds),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    records: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []

    print("  - raw_xgb", flush=True)
    try:
        record, _ = _run_encoded_xgb(
            "raw_xgb",
            X_train,
            X_test,
            y_train,
            y_test,
            seed=seed,
            threads=threads,
        )
        record.update(base)
        record.update({"status": "ok", "error": ""})
        records.append(record)
        print(_compact(record), flush=True)
    except Exception as exc:
        records.append(_error_record(base, "raw_xgb", exc))
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), flush=True)

    try:
        fe, fe_train, fe_test, fe_meta = _fit_ace_features(
            X_train,
            X_test,
            y_train,
            effort=ace_effort,
        )
    except Exception as exc:
        for experiment in ("ace_fe_xgb", "ace_fe_l1_xgb", "ace_fe_varclus_xgb"):
            records.append(_error_record(base, experiment, exc))
        print(
            json.dumps(
                {
                    "status": "error",
                    "stage": "ace_feature_engineering",
                    "error": f"{type(exc).__name__}: {exc}",
                },
                indent=2,
            ),
            flush=True,
        )
        return records, selected_rows

    print("  - ace_fe_xgb", flush=True)
    try:
        record, _ = _run_encoded_xgb(
            "ace_fe_xgb",
            fe_train,
            fe_test,
            y_train,
            y_test,
            seed=seed,
            threads=threads,
            shared_seconds=fe_meta["ace_feature_eng_seconds"],
            metadata=fe_meta,
        )
        record.update(base)
        record.update({"status": "ok", "error": ""})
        records.append(record)
        print(_compact(record), flush=True)
    except Exception as exc:
        records.append(_error_record(base, "ace_fe_xgb", exc, fe_meta))
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), flush=True)

    print("  - ace_fe_l1_xgb", flush=True)
    try:
        record, selected = _run_ace_l1(
            fe_train,
            fe_test,
            y_train,
            y_test,
            seed=seed,
            threads=threads,
            l1_fit_limit=l1_fit_limit,
            fe_meta=fe_meta,
        )
        record.update(base)
        record.update({"status": "ok", "error": ""})
        records.append(record)
        selected_rows.extend(
            {
                "dataset": spec.key,
                "openml_id": spec.openml_id,
                "experiment": "ace_fe_l1_xgb",
                "feature": str(name),
            }
            for name in selected
        )
        print(_compact(record), flush=True)
    except Exception as exc:
        records.append(_error_record(base, "ace_fe_l1_xgb", exc, fe_meta))
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), flush=True)

    print("  - ace_fe_varclus_xgb", flush=True)
    try:
        record, selected = _run_ace_varclus(
            fe_train,
            fe_test,
            y_train,
            y_test,
            seed=seed,
            threads=threads,
            fe_meta=fe_meta,
        )
        record.update(base)
        record.update({"status": "ok", "error": ""})
        records.append(record)
        selected_rows.extend(
            {
                "dataset": spec.key,
                "openml_id": spec.openml_id,
                "experiment": "ace_fe_varclus_xgb",
                "feature": str(name),
            }
            for name in selected
        )
        print(_compact(record), flush=True)
    except Exception as exc:
        records.append(_error_record(base, "ace_fe_varclus_xgb", exc, fe_meta))
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), flush=True)

    return records, selected_rows


def _error_record(
    base: dict[str, Any],
    experiment: str,
    exc: Exception,
    metadata: dict[str, Any] | None = None,
):
    return {
        **base,
        **(metadata or {}),
        "experiment": experiment,
        "status": "error",
        "error": f"{type(exc).__name__}: {exc}",
    }


def _compact(record: dict[str, Any]) -> str:
    return json.dumps(
        {
            "status": record.get("status", "ok"),
            "model_input_features": record.get("model_input_features"),
            "test_gini": record.get("test_gini"),
            "test_ks": record.get("test_ks"),
            "test_auprc": record.get("test_auprc"),
            "gap": record.get("gini_generalization_gap"),
            "seconds": record.get("experiment_total_seconds"),
        },
        indent=2,
        default=str,
    )


def aggregate_summary(results: pd.DataFrame) -> pd.DataFrame:
    ok = results.loc[results["status"] == "ok"].copy()
    if ok.empty:
        return pd.DataFrame()
    pivot = ok.pivot_table(
        index="key",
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
    ok = ok.merge(ranks, on=["key", "experiment"], how="left")
    winner_idx = ok.groupby("key")["test_gini"].idxmax()
    winners = ok.loc[winner_idx, "experiment"].value_counts().to_dict()

    rows = []
    for experiment in EXPERIMENTS:
        group = ok.loc[ok["experiment"] == experiment]
        if group.empty:
            continue
        rows.append(
            {
                "experiment": experiment,
                "completed_datasets": int(len(group)),
                "gini_wins": int(winners.get(experiment, 0)),
                "mean_gini_rank": float(group["dataset_gini_rank"].mean()),
                "median_test_gini": float(group["test_gini"].median()),
                "mean_test_gini": float(group["test_gini"].mean()),
                "q25_test_gini": float(group["test_gini"].quantile(0.25)),
                "median_test_ks": float(group["test_ks"].median()),
                "median_test_auprc": float(group["test_auprc"].median()),
                "median_gini_gap": float(group["gini_generalization_gap"].median()),
                "median_model_features": float(group["model_input_features"].median()),
                "median_total_seconds": float(group["experiment_total_seconds"].median()),
            }
        )
    return pd.DataFrame(rows)


def varclus_value_table(results: pd.DataFrame) -> pd.DataFrame:
    ok = results.loc[results["status"] == "ok"].copy()
    rows: list[dict[str, Any]] = []
    for key, group in ok.groupby("key", sort=False):
        by_exp = {row.experiment: row for row in group.itertuples(index=False)}
        raw = by_exp.get("raw_xgb")
        fe = by_exp.get("ace_fe_xgb")
        l1 = by_exp.get("ace_fe_l1_xgb")
        vc = by_exp.get("ace_fe_varclus_xgb")
        if fe is None or vc is None:
            continue

        fe_gini = float(fe.test_gini)
        vc_gini = float(vc.test_gini)
        l1_gini = float(l1.test_gini) if l1 is not None else np.nan
        raw_gini = float(raw.test_gini) if raw is not None else np.nan
        fe_features = int(fe.model_input_features)
        vc_features = int(vc.model_input_features)
        l1_features = int(l1.model_input_features) if l1 is not None else np.nan
        ace_candidates = int(getattr(vc, "features_after_ace_fe", 0) or 0)

        rows.append(
            {
                "key": key,
                "raw_test_gini": raw_gini,
                "ace_fe_test_gini": fe_gini,
                "ace_fe_l1_test_gini": l1_gini,
                "ace_fe_varclus_test_gini": vc_gini,
                "ace_fe_gain_vs_raw": fe_gini - raw_gini if np.isfinite(raw_gini) else np.nan,
                "l1_delta_gini_vs_ace_fe": l1_gini - fe_gini if np.isfinite(l1_gini) else np.nan,
                "varclus_delta_gini_vs_ace_fe": vc_gini - fe_gini,
                "varclus_delta_gini_vs_l1": vc_gini - l1_gini if np.isfinite(l1_gini) else np.nan,
                "varclus_gini_retention_vs_ace_fe": (
                    vc_gini / fe_gini if abs(fe_gini) > 1e-12 else np.nan
                ),
                "varclus_within_0_005_gini": bool(vc_gini >= fe_gini - 0.005),
                "varclus_within_0_01_gini": bool(vc_gini >= fe_gini - 0.01),
                "ace_fe_model_features": fe_features,
                "ace_fe_l1_model_features": l1_features,
                "varclus_model_features": vc_features,
                "ace_candidates_before_varclus": ace_candidates,
                "varclus_reduction_vs_ace_candidates": (
                    1.0 - vc_features / ace_candidates if ace_candidates > 0 else np.nan
                ),
                "varclus_reduction_vs_ace_fe_model_inputs": (
                    1.0 - vc_features / fe_features if fe_features > 0 else np.nan
                ),
                "varclus_reduction_vs_l1_model_inputs": (
                    1.0 - vc_features / l1_features
                    if np.isfinite(l1_features) and l1_features > 0
                    else np.nan
                ),
                "ace_fe_seconds": float(fe.experiment_total_seconds),
                "ace_fe_l1_seconds": (
                    float(l1.experiment_total_seconds) if l1 is not None else np.nan
                ),
                "varclus_seconds": float(vc.experiment_total_seconds),
                "varclus_runtime_ratio_vs_ace_fe": (
                    float(vc.experiment_total_seconds) / float(fe.experiment_total_seconds)
                    if float(fe.experiment_total_seconds) > 0
                    else np.nan
                ),
                "varclus_runtime_ratio_vs_l1": (
                    float(vc.experiment_total_seconds) / float(l1.experiment_total_seconds)
                    if l1 is not None and float(l1.experiment_total_seconds) > 0
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def markdown_summary(
    results: pd.DataFrame,
    aggregate: pd.DataFrame,
    value: pd.DataFrame,
    info: dict[str, Any],
) -> str:
    lines = [
        "# ACE four-pipeline ablation benchmark",
        "",
        f"Generated: {info['timestamp_utc']}",
        f"Machine: {info.get('mac_cpu_brand') or info.get('platform')}",
        f"Logical cores: {info.get('logical_cores')}",
        f"RAM GB: {info.get('memory_gb')}",
        "",
        "1. raw -> default XGBoost",
        "2. ace-featureEng -> default XGBoost",
        "3. ace-featureEng -> L1 logistic selector -> default XGBoost",
        "4. ace-featureEng -> ace-varclus -> default XGBoost",
        "",
        "The three ACE branches share the exact same fitted ace-featureEng output per dataset.",
        "XGBoost predictive hyperparameters remain at defaults; only execution parallelism is set.",
        "",
    ]
    if not aggregate.empty:
        lines += [
            "## Aggregate comparison",
            "",
            "~~~text",
            aggregate.round(5).to_string(index=False),
            "~~~",
            "",
        ]
    if not value.empty:
        value_cols = [
            "key",
            "ace_fe_gain_vs_raw",
            "l1_delta_gini_vs_ace_fe",
            "varclus_delta_gini_vs_ace_fe",
            "varclus_delta_gini_vs_l1",
            "varclus_gini_retention_vs_ace_fe",
            "varclus_reduction_vs_ace_candidates",
            "varclus_model_features",
            "varclus_seconds",
        ]
        lines += [
            "## VarClus incremental value",
            "",
            "~~~text",
            value.loc[:, value_cols].round(5).to_string(index=False),
            "~~~",
            "",
            f"Datasets where VarClus preserves ACE Gini within 0.005: "
            f"{int(value['varclus_within_0_005_gini'].sum())} / {len(value)}",
            f"Datasets where VarClus preserves ACE Gini within 0.01: "
            f"{int(value['varclus_within_0_01_gini'].sum())} / {len(value)}",
            f"Median VarClus Gini retention vs ACE FE: "
            f"{value['varclus_gini_retention_vs_ace_fe'].median():.4f}",
            f"Median VarClus reduction vs ACE candidate columns: "
            f"{value['varclus_reduction_vs_ace_candidates'].median():.1%}",
            "",
        ]

    cols = [
        "key",
        "experiment",
        "raw_features",
        "generated_features",
        "features_after_ace_fe",
        "business_semantic_coverage",
        "business_planned_features",
        "model_input_features",
        "test_gini",
        "test_ks",
        "test_auprc",
        "gini_generalization_gap",
        "experiment_total_seconds",
        "status",
    ]
    available = [c for c in cols if c in results.columns]
    lines += [
        "## Dataset results",
        "",
        "~~~text",
        results.loc[:, available].round(5).to_string(index=False),
        "~~~",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Four-pipeline ablation of ace-featureEng and ace-varclus."
    )
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--l1-fit-limit", type=int, default=DEFAULT_L1_FIT_LIMIT)
    parser.add_argument(
        "--ace-effort",
        choices=("auto", "fast", "balanced", "full"),
        default="auto",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    threads = int(os.environ.get("ACE_BENCH_THREADS", os.cpu_count() or 1))
    keys = [d.key for d in RISK_DATASETS]
    if args.datasets != "all":
        requested = [x.strip() for x in args.datasets.split(",") if x.strip()]
        unknown = sorted(set(requested) - set(DATASETS_BY_KEY))
        if unknown:
            raise SystemExit(f"Unknown datasets: {unknown}")
        keys = requested

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or (
        Path(__file__).parent / "results" / f"ace_ablation_{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    info = system_info()
    info["threads_requested"] = threads
    info["ace_effort"] = args.ace_effort
    (output_dir / "system_info.json").write_text(
        json.dumps(info, indent=2, default=str)
    )
    print(json.dumps(info, indent=2, default=str), flush=True)

    all_records: list[dict[str, Any]] = []
    all_selected: list[dict[str, Any]] = []

    for pos, key in enumerate(keys, 1):
        spec = DATASETS_BY_KEY[key]
        print(
            f"\n[{pos}/{len(keys)}] {spec.label} (OpenML {spec.openml_id})",
            flush=True,
        )
        try:
            records, selected = benchmark_dataset(
                spec,
                seed=args.seed,
                test_size=args.test_size,
                threads=threads,
                l1_fit_limit=args.l1_fit_limit,
                ace_effort=args.ace_effort,
            )
        except Exception as exc:
            records = [
                {
                    **asdict(spec),
                    "experiment": experiment,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                for experiment in EXPERIMENTS
            ]
            selected = []

        all_records.extend(records)
        all_selected.extend(selected)
        pd.DataFrame(all_records).to_csv(output_dir / "results.csv", index=False)
        if all_selected:
            pd.DataFrame(all_selected).to_csv(
                output_dir / "selected_features.csv",
                index=False,
            )

    results = pd.DataFrame(all_records)
    aggregate = aggregate_summary(results)
    value = varclus_value_table(results)

    results.to_csv(output_dir / "results.csv", index=False)
    results.to_json(output_dir / "results.json", orient="records", indent=2)
    aggregate.to_csv(output_dir / "aggregate.csv", index=False)
    value.to_csv(output_dir / "varclus_value.csv", index=False)
    if all_selected:
        pd.DataFrame(all_selected).to_csv(
            output_dir / "selected_features.csv",
            index=False,
        )

    summary = markdown_summary(results, aggregate, value, info)
    (output_dir / "SUMMARY.md").write_text(summary)
    print("\n" + summary, flush=True)
    print(f"Results: {output_dir.resolve()}", flush=True)

    expected = len(keys) * len(EXPERIMENTS)
    ok = int((results["status"] == "ok").sum())
    if ok < expected:
        print(
            f"WARNING: {ok} / {expected} experiment runs completed.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
