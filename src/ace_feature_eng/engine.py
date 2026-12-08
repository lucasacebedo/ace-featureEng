from __future__ import annotations

import json
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import _reference

try:
    from . import _native  # type: ignore[attr-defined]
except Exception:  # pragma: no cover - source checkout before maturin build
    _native = None


Backend = Literal["auto", "rust", "gpu", "python"]


class AceFeatureEngineer(TransformerMixin, BaseEstimator):
    """Risk-first automatic feature synthesis.

    Defaults are deliberately opinionated: semantic role inference, bounded-depth
    candidate grammar, cardinality gating, and resilient acceleration are automatic.
    """

    def __init__(
        self,
        *,
        backend: Backend = "auto",
        max_features: int | None = None,
        keep_original: bool = True,
        output: Literal["pandas", "numpy"] = "pandas",
    ) -> None:
        self.backend = backend
        self.max_features = max_features
        self.keep_original = keep_original
        self.output = output

    def _infer(self, X: pd.DataFrame) -> tuple[list[str], list[int]]:
        roles: list[str] = []
        unique_counts: list[int] = []
        for name in X.columns:
            s = X[name]
            unique = int(s.nunique(dropna=True))
            unique_counts.append(unique)
            is_numeric = bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))
            if _native is not None:
                roles.append(str(_native.infer_role(str(name), unique, is_numeric)))
            else:
                roles.append(_reference.infer_role(str(name), unique, is_numeric))
        return roles, unique_counts

    def fit(self, X: pd.DataFrame, y: Any = None):
        frame = pd.DataFrame(X).copy(deep=False)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = len(frame.columns)
        self.roles_, self.unique_counts_ = self._infer(frame)
        self.auto_config_ = _reference.AutoConfig.resolve(len(frame), len(frame.columns))
        if _native is not None:
            raw = _native.plan_feature_specs(
                [str(c) for c in frame.columns], self.roles_, self.unique_counts_, len(frame)
            )
            specs = json.loads(raw)
        else:
            specs = _reference.plan_feature_specs(
                [str(c) for c in frame.columns], self.roles_, self.unique_counts_, len(frame)
            )
        limit = self.max_features if self.max_features is not None else self.auto_config_.max_features
        self.feature_specs_ = specs[: int(limit)]
        self.generated_feature_names_ = [s["name"] for s in self.feature_specs_]
        self.backend_, self.device_, self.backend_reason_ = self._resolve_backend(len(frame))
        return self

    def _resolve_backend(self, rows: int) -> tuple[str, str | None, str]:
        requested = self.backend
        native_available = _native is not None
        if not native_available:
            return "python", None, "native extension unavailable; Python reference fallback"
        if requested == "python":
            return "python", None, "explicit Python reference backend"
        gpu_ok, gpu_name, gpu_backend, gpu_reason = _native.gpu_info()
        work = rows * max(1, len(getattr(self, "feature_specs_", [])))
        if requested == "gpu" or (requested == "auto" and work >= self.auto_config_.gpu_min_cells):
            if gpu_ok:
                return "rust", gpu_name, f"GPU discovered via {gpu_backend}; alpha mixed grammar uses Rust CPU for non-dense operators"
            return "rust", None, f"GPU unavailable ({gpu_reason}); resilient Rust CPU fallback"
        return "rust", None, "automatic planner selected Rust CPU"

    def transform(self, X: pd.DataFrame):
        if not hasattr(self, "feature_specs_"):
            raise RuntimeError("AceFeatureEngineer must be fitted before transform")
        frame = pd.DataFrame(X).copy(deep=False)
        missing = [c for c in self.feature_names_in_ if c not in frame.columns]
        if missing:
            raise ValueError(f"Missing columns at transform: {missing[:5]}")
        frame = frame.loc[:, self.feature_names_in_]
        matrix, _, _ = _reference._encode_frame(frame)
        if self.backend_ == "rust" and _native is not None:
            try:
                generated = np.asarray(_native.transform_cpu(matrix, json.dumps(self.feature_specs_)))
            except Exception as exc:
                self.backend_reason_ = f"Rust execution failed ({exc}); Python CPU fallback"
                self.backend_ = "python"
                generated = _reference.transform_reference(matrix, self.feature_specs_)
        else:
            generated = _reference.transform_reference(matrix, self.feature_specs_)
        generated_frame = pd.DataFrame(generated, columns=self.generated_feature_names_, index=frame.index)
        for spec in self.feature_specs_:
            if spec["output_kind"] in {"category_code", "flag"}:
                generated_frame[spec["name"]] = generated_frame[spec["name"]].astype("Int64").astype("category")
        if self.keep_original:
            result = pd.concat([frame, generated_frame], axis=1)
        else:
            result = generated_frame
        return result if self.output == "pandas" else result.to_numpy()

    def get_feature_names_out(self, input_features=None):
        original = list(self.feature_names_in_) if self.keep_original else []
        return np.asarray(original + self.generated_feature_names_, dtype=object)

    def feature_plan(self) -> pd.DataFrame:
        return pd.DataFrame(self.feature_specs_)

    def diagnostics(self) -> dict[str, Any]:
        return {
            "backend": self.backend_,
            "device": self.device_,
            "reason": self.backend_reason_,
            "roles": dict(zip(self.feature_names_in_, self.roles_, strict=True)),
            "generated": len(self.feature_specs_),
            "config": self.auto_config_.__dict__,
        }


def make_risk_pipeline(estimator=None, *, feature_engineer: AceFeatureEngineer | None = None, varclus: bool = True):
    """Compose ace-featureEng -> ace-varclus -> estimator with sklearn Pipeline."""
    from sklearn.pipeline import Pipeline

    steps: list[tuple[str, Any]] = [("features", feature_engineer or AceFeatureEngineer())]
    if varclus:
        try:
            from varclus_ace import VarClusACE
        except ImportError as exc:
            raise ImportError(
                "ace-varclus is not installed. Install it from https://github.com/lucasacebedo/ace-varclus or call make_risk_pipeline(..., varclus=False)."
            ) from exc
        steps.append(("varclus", VarClusACE()))
    if estimator is not None:
        steps.append(("model", estimator))
    return Pipeline(steps)
