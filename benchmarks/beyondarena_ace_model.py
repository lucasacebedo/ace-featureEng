"""BeyondArena robustness adapter for ace-featureEng + ace-varclus.

This is intentionally a *validation* model, not a leaderboard entrant.  The
downstream predictor is a sklearn Dummy model so predictive score cannot hide or
confound failures in feature engineering / variable selection.  Every fit and
predict path executes both libraries and appends JSONL diagnostics.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from autogluon.core.models import AbstractModel
from sklearn.dummy import DummyClassifier, DummyRegressor
from tabarena.utils.config_utils import ConfigGenerator

from ace_feature_eng import AceFeatureEngineer
from varclus_ace import VarClusACE


def _append_record(record: dict[str, Any]) -> None:
    path = Path(os.environ.get("ACE_ARENA_LOG", "benchmarks/results/beyondarena_smoke.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


class AceRobustnessModel(AbstractModel):
    """Exercise ace-featureEng and ace-varclus on raw TabArena frames."""

    ag_key = "ACEROBUSTNESS"
    ag_name = "AceRobustness"

    def preprocess(self, X: pd.DataFrame, **kwargs) -> pd.DataFrame:
        # Keep raw pandas dtypes.  The two ace libraries own preprocessing.
        return X

    @classmethod
    def supported_problem_types(cls) -> list[str]:
        return ["binary", "multiclass", "regression"]

    @classmethod
    def config_generator(cls) -> ConfigGenerator:
        return ConfigGenerator(search_space={}, model_cls=cls, manual_configs=[{}])

    def _fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> None:
        started = time.perf_counter()
        X = pd.DataFrame(self.preprocess(X, y=y)).copy(deep=False)
        y_arr = np.asarray(y)

        record: dict[str, Any] = {
            "phase": "fit",
            "model_path": str(getattr(self, "path", "")),
            "model_name": str(getattr(self, "name", self.ag_name)),
            "problem_type": str(self.problem_type),
            "rows": int(len(X)),
            "raw_features": int(X.shape[1]),
            "status": "started",
        }
        try:
            t0 = time.perf_counter()
            # Binary tasks exercise supervised FE ranking; multiclass/regression
            # exercise the generic, target-free discovery grammar.
            fe_target = y_arr if self.problem_type == "binary" else None
            self.fe_ = AceFeatureEngineer(
                backend="auto",
                effort="auto",
                keep_original=False,
                output="pandas",
                quality_filter=self.problem_type == "binary",
                random_state=42,
            )
            fe_train = self.fe_.fit_transform(X, fe_target)
            fe_seconds = time.perf_counter() - t0

            t0 = time.perf_counter()
            self.varclus_ = VarClusACE(
                optimization="auto",
                backend="auto",
                output="encoded",
                random_state=42,
            )
            selected = self.varclus_.fit_transform(fe_train, y_arr)
            varclus_seconds = time.perf_counter() - t0

            # The dummy predictor deliberately removes downstream estimator
            # quality/runtime from this robustness benchmark.
            zeros = np.zeros((len(X), 1), dtype=np.float64)
            if self.problem_type == "regression":
                self.model = DummyRegressor(strategy="mean")
            else:
                self.model = DummyClassifier(strategy="prior")
            self.model.fit(zeros, y_arr)

            record.update(
                {
                    "status": "ok",
                    "fe_seconds": float(fe_seconds),
                    "fe_backend": str(getattr(self.fe_, "backend_", "")),
                    "fe_generated_features": int(fe_train.shape[1]),
                    "fe_fit_timings": getattr(self.fe_, "fit_timings_", {}),
                    "varclus_seconds": float(varclus_seconds),
                    "varclus_backend": str(getattr(self.varclus_, "backend_", "")),
                    "varclus_selected_features": int(selected.shape[1]),
                    "varclus_timings": getattr(self.varclus_, "timings_", {}),
                    "total_seconds": float(time.perf_counter() - started),
                }
            )
            _append_record(record)
        except Exception as exc:
            record.update(
                {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "total_seconds": float(time.perf_counter() - started),
                }
            )
            _append_record(record)
            raise

    def _transform_ace(self, X: pd.DataFrame) -> np.ndarray:
        X = pd.DataFrame(self.preprocess(X)).copy(deep=False)
        started = time.perf_counter()
        record: dict[str, Any] = {
            "phase": "predict_transform",
            "model_path": str(getattr(self, "path", "")),
            "problem_type": str(self.problem_type),
            "rows": int(len(X)),
            "raw_features": int(X.shape[1]),
            "status": "started",
        }
        try:
            fe_out = self.fe_.transform(X)
            selected = self.varclus_.transform(fe_out)
            record.update(
                {
                    "status": "ok",
                    "fe_generated_features": int(fe_out.shape[1]),
                    "varclus_selected_features": int(selected.shape[1]),
                    "total_seconds": float(time.perf_counter() - started),
                }
            )
            _append_record(record)
            return np.asarray(selected)
        except Exception as exc:
            record.update(
                {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "total_seconds": float(time.perf_counter() - started),
                }
            )
            _append_record(record)
            raise

    def _predict(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        selected = self._transform_ace(X)
        zeros = np.zeros((selected.shape[0], 1), dtype=np.float64)
        return np.asarray(self.model.predict(zeros))

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        selected = self._transform_ace(X)
        zeros = np.zeros((selected.shape[0], 1), dtype=np.float64)
        if self.problem_type == "regression":
            return np.asarray(self.model.predict(zeros))
        raw = np.asarray(self.model.predict_proba(zeros))
        return self._convert_proba_to_unified_form(raw)
