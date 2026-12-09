"""Benchmark ace-featureEng + ace-varclus on a local CSV file."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from varclus_ace import VarClusACE

from ace_feature_eng import AceFeatureEngineer


def read_csv_robust(path: Path) -> tuple[pd.DataFrame, str, str]:
    attempts = [
        ("utf-8", ","),
        ("utf-8", ";"),
        ("cp1252", ";"),
        ("latin1", ";"),
        ("cp1252", ","),
        ("latin1", ","),
    ]
    errors = []
    for encoding, sep in attempts:
        try:
            frame = pd.read_csv(
                path,
                sep=sep,
                encoding=encoding,
                low_memory=False,
            )
            if frame.shape[1] > 1:
                return frame, encoding, sep
        except Exception as exc:
            errors.append(f"{encoding}/{sep}: {exc}")
    raise RuntimeError("Could not read CSV: " + " | ".join(errors))



def top_binary_gini(
    frame: pd.DataFrame,
    y: np.ndarray,
    *,
    top_n: int = 10,
) -> dict[str, float]:
    if len(np.unique(y)) != 2 or frame.shape[1] == 0:
        return {
            "top1_gini": float("nan"),
            "top10_mean_gini": float("nan"),
        }

    scores: list[float] = []
    for column in frame.columns:
        series = pd.to_numeric(frame[column], errors="coerce")
        values = series.to_numpy(dtype=np.float64)
        finite = np.isfinite(values)
        if finite.sum() < 2:
            continue
        observed = values[finite]
        if float(np.nanstd(observed)) <= 1e-12:
            continue
        fill = float(np.nanmedian(observed))
        clean = np.where(finite, values, fill)
        try:
            auc = float(roc_auc_score(y, clean))
        except ValueError:
            continue
        gini = abs(2.0 * auc - 1.0)
        scores.append(gini)

    if not scores:
        return {
            "top1_gini": float("nan"),
            "top10_mean_gini": float("nan"),
        }

    scores.sort(reverse=True)
    top = scores[: min(top_n, len(scores))]
    return {
        "top1_gini": float(scores[0]),
        "top10_mean_gini": float(np.mean(top)),
    }

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--target", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    path = Path(args.file).expanduser().resolve()
    load_started = time.perf_counter()
    df, encoding, sep = read_csv_robust(path)
    load_seconds = time.perf_counter() - load_started

    if args.target not in df.columns:
        raise KeyError(
            f"Target {args.target!r} not found. Columns: {list(df.columns)}"
        )

    valid = df[args.target].notna()
    df = df.loc[valid].reset_index(drop=True)
    y_raw = df.pop(args.target)

    classes, y = np.unique(
        y_raw.astype("string").to_numpy(),
        return_inverse=True,
    )
    if len(classes) < 2:
        raise ValueError("Target needs at least two observed classes.")

    X = df
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=args.seed,
        stratify=y,
    )
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)

    fe = AceFeatureEngineer()

    t0 = time.perf_counter()
    fe.fit(X_train, y_train if len(classes) == 2 else None)
    fe_fit_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    fe_train = fe.transform(X_train)
    fe_train_transform_seconds = time.perf_counter() - t0
    fe_train_internal = dict(getattr(fe, "last_transform_timings_", {}))

    t0 = time.perf_counter()
    fe_test = fe.transform(X_test)
    fe_test_transform_seconds = time.perf_counter() - t0
    fe_test_internal = dict(getattr(fe, "last_transform_timings_", {}))

    fe_train = pd.DataFrame(fe_train).reset_index(drop=True)
    fe_test = pd.DataFrame(fe_test).reset_index(drop=True)
    fe_train.columns = [str(column) for column in fe_train.columns]
    fe_test.columns = [str(column) for column in fe_test.columns]

    derived_features = int(len(fe.generated_feature_names_))
    materialization_seconds = (
        fe_train_transform_seconds + fe_test_transform_seconds
    )
    fe_total_seconds = fe_fit_seconds + materialization_seconds
    total_features_after_fe = int(X.shape[1] + derived_features)
    derived_cells = int(len(X) * derived_features)

    selector = VarClusACE()

    t0 = time.perf_counter()
    selector.fit(fe_train, y_train)
    varclus_fit_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    selected_train = selector.transform(fe_train)
    varclus_train_transform_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    selected_test = selector.transform(fe_test)
    varclus_test_transform_seconds = time.perf_counter() - t0

    varclus_total_seconds = (
        varclus_fit_seconds
        + varclus_train_transform_seconds
        + varclus_test_transform_seconds
    )

    quality_raw = top_binary_gini(X_train, y_train)
    quality_fe = top_binary_gini(fe_train, y_train)
    selected_train_frame = pd.DataFrame(
        selected_train,
        columns=[str(column) for column in selector.get_feature_names_out()],
    )
    quality_varclus = top_binary_gini(selected_train_frame, y_train)

    clusters = list(selector.cluster_model_.clusters)
    cluster_sizes = [
        (int(cluster_id), int(len(cluster)))
        for cluster_id, cluster in enumerate(clusters)
    ]

    varclus_timings = {
        str(key): float(value)
        for key, value in getattr(selector, "timings_", {}).items()
    }

    result = {
        "file": str(path),
        "encoding": encoding,
        "separator": sep,
        "load_seconds": load_seconds,
        "rows": int(len(X)),
        "raw_features": int(X.shape[1]),
        "classes": int(len(classes)),
        "target_distribution": {
            str(label): int((y_raw.astype("string") == str(label)).sum())
            for label in classes
        },
        "derived_features": derived_features,
        "total_features_after_fe": total_features_after_fe,
        "fe_discovery_seconds": float(fe_fit_seconds),
        "fe_materialization_seconds": float(materialization_seconds),
        "fe_total_seconds": float(fe_total_seconds),
        "fe_train_internal_timings": fe_train_internal,
        "fe_test_internal_timings": fe_test_internal,
        "derived_cells": derived_cells,
        "derived_cells_per_second": float(
            derived_cells / max(materialization_seconds, 1e-12)
        ),
        "fe_backend": str(getattr(fe, "backend_", "")),
        "fe_backend_reason": str(getattr(fe, "backend_reason_", "")),
        "varclus_fit_seconds": float(varclus_fit_seconds),
        "varclus_train_transform_seconds": float(
            varclus_train_transform_seconds
        ),
        "varclus_test_transform_seconds": float(
            varclus_test_transform_seconds
        ),
        "varclus_total_seconds": float(varclus_total_seconds),
        "varclus_internal_timings": varclus_timings,
        "varclus_selected_features": int(
            len(selector.selected_feature_indices_)
        ),
        "varclus_output_columns": int(
            np.asarray(selected_train).shape[1]
        ),
        "varclus_clusters": int(len(clusters)),
        "varclus_cluster_sizes": cluster_sizes,
        "raw_top1_gini": quality_raw["top1_gini"],
        "raw_top10_mean_gini": quality_raw["top10_mean_gini"],
        "fe_top1_gini": quality_fe["top1_gini"],
        "fe_top10_mean_gini": quality_fe["top10_mean_gini"],
        "varclus_top1_gini": quality_varclus["top1_gini"],
        "varclus_top10_mean_gini": quality_varclus["top10_mean_gini"],
        "varclus_backend": str(getattr(selector, "backend_", "")),
        "varclus_backend_reason": str(
            getattr(selector, "backend_reason_", "")
        ),
        "pipeline_seconds": float(
            fe_total_seconds + varclus_total_seconds
        ),
    }

    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
