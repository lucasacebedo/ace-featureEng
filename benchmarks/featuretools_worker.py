from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import featuretools as ft
import pandas as pd


def _entityset(name: str, frame: pd.DataFrame) -> ft.EntitySet:
    frame = frame.reset_index(drop=True).copy()
    frame.insert(0, "__row_id", range(len(frame)))
    entityset = ft.EntitySet(id=name)
    return entityset.add_dataframe(
        dataframe_name="data",
        dataframe=frame,
        index="__row_id",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--train-out", type=Path, required=True)
    parser.add_argument("--test-out", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    train = pd.read_csv(args.train, low_memory=False)
    test = pd.read_csv(args.test, low_memory=False)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Could not infer format.*",
            category=UserWarning,
        )
        train_es = _entityset("train_es", train)
        train_matrix, definitions = ft.dfs(
            entityset=train_es,
            target_dataframe_name="data",
            n_jobs=-1,
        )
        test_es = _entityset("test_es", test)
        test_matrix = ft.calculate_feature_matrix(
            features=definitions,
            entityset=test_es,
            n_jobs=-1,
        )

    train_matrix = train_matrix.sort_index().reset_index(drop=True)
    test_matrix = test_matrix.sort_index().reset_index(drop=True)
    if "__row_id" in train_matrix.columns:
        train_matrix = train_matrix.drop(columns=["__row_id"])
    if "__row_id" in test_matrix.columns:
        test_matrix = test_matrix.drop(columns=["__row_id"])

    train_matrix.to_csv(args.train_out, index=False)
    test_matrix.to_csv(args.test_out, index=False)
    args.metadata.write_text(
        json.dumps(
            {
                "featuretools_version": ft.__version__,
                "pandas_version": pd.__version__,
                "featuretools_feature_definitions": int(len(definitions)),
                "worker_python_major_minor": "3.12",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
