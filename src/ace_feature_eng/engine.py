from __future__ import annotations

import json
import time
import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import _reference
from .budget import ExecutionPreview, PlanEstimate, choose_effort, policy_for
from .business import (
    business_semantic_summary,
    plan_business_features,
    plan_business_window_features,
)
from .planner import apply_directive, apply_series_directive, build_context, request_directive
from .quality import rank_binary_features, select_complementary_features, stratified_sample_indices
from .temporal import (
    TEMPORAL_METRICS,
    TemporalGroup,
    detect_temporal_groups,
    plan_window_features,
    temporal_feature_names,
    transform_temporal_reference,
)

try:
    from . import _native  # type: ignore[attr-defined]
except Exception:  # pragma: no cover - source checkout before maturin build
    _native = None


Backend = Literal["auto", "rust", "gpu", "python"]
Effort = Literal["auto", "fast", "balanced", "full"]
PlannerMode = Literal["deterministic", "hybrid"]


class AceFeatureEngineer(TransformerMixin, BaseEstimator):
    """Quality-first automatic feature discovery with a Rust execution core.

    The default path is deliberately simple: infer semantics, discover temporal
    structure, build a bounded candidate graph, calibrate actual throughput on a
    tiny sample, and choose the richest plan that fits the latency budget.
    Expensive candidates are explored on a bounded discovery sample when y is
    available, then only survivors are materialized on the full data.
    """

    def __init__(
        self,
        *,
        backend: Backend = "auto",
        effort: Effort = "auto",
        max_wait_seconds: float | None = 30.0,
        max_memory_mb: float | None = 1024.0,
        max_features: int | None = None,
        keep_original: bool = True,
        output: Literal["pandas", "numpy"] = "pandas",
        quality_filter: bool = True,
        planner: PlannerMode = "deterministic",
        planner_callback: Any = None,
        random_state: int = 42,
    ) -> None:
        self.backend = backend
        self.effort = effort
        self.max_wait_seconds = max_wait_seconds
        self.max_memory_mb = max_memory_mb
        self.max_features = max_features
        self.keep_original = keep_original
        self.output = output
        self.quality_filter = quality_filter
        self.planner = planner
        self.planner_callback = planner_callback
        self.random_state = random_state

    def _infer(self, frame: pd.DataFrame) -> tuple[list[str], list[int]]:
        sample_rows = min(len(frame), 8_192)
        if sample_rows < len(frame):
            positions = np.linspace(0, len(frame) - 1, sample_rows, dtype=np.int64)
            profile = frame.iloc[positions]
        else:
            profile = frame

        roles: list[str] = []
        unique_counts: list[int] = []
        for name in frame.columns:
            series = frame[name]
            sample_series = profile[name]
            sample_unique = int(sample_series.nunique(dropna=True))
            if sample_rows < len(frame) and sample_unique >= max(32, sample_rows // 2):
                unique = len(frame)
            else:
                unique = sample_unique
            unique_counts.append(unique)
            is_numeric = bool(
                pd.api.types.is_numeric_dtype(series)
                and not pd.api.types.is_bool_dtype(series)
            )
            if _native is not None:
                roles.append(str(_native.infer_role(str(name), unique, is_numeric)))
            else:
                roles.append(_reference.infer_role(str(name), unique, is_numeric))
        return roles, unique_counts

    @staticmethod
    def _dedupe_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_name: dict[str, dict[str, Any]] = {}
        for spec in specs:
            name = str(spec["name"])
            existing = by_name.get(name)
            if existing is None or float(spec.get("priority", 0.0)) > float(
                existing.get("priority", 0.0)
            ):
                by_name[name] = dict(spec)
        return sorted(
            by_name.values(),
            key=lambda item: float(item.get("priority", 0.0)),
            reverse=True,
        )

    def _fallback_identity_specs(
        self,
        names: list[str],
    ) -> list[dict[str, Any]]:
        """Guarantee a non-empty numeric representation when discovery finds nothing.

        This path is intentionally dormant for ordinary datasets. It is activated
        only when both the feature grammar and temporal planner return zero
        candidates, which can happen on tiny categorical-only tables.
        """
        specs: list[dict[str, Any]] = []
        cap = min(
            len(names),
            self.max_features or self.auto_config_.max_features,
        )
        for index, (name, role, unique) in enumerate(
            zip(names, self.roles_, self.unique_counts_, strict=True)
        ):
            if len(specs) >= cap:
                break
            if role == "flag":
                output_kind = "flag"
            elif role in {
                "segment",
                "status",
                "category",
                "identifier",
                "date",
            }:
                output_kind = "category_code"
            else:
                output_kind = "numeric"
            specs.append(
                {
                    "name": f"{_reference._clean(name)}_identity",
                    "family": "identity_fallback",
                    "operator": "identity",
                    "inputs": [index],
                    "depth": 1,
                    "estimated_cardinality": int(unique),
                    "output_kind": output_kind,
                    "priority": -100.0,
                }
            )
        return specs

    @staticmethod
    def _observed_missing_inputs(frame: pd.DataFrame) -> set[int]:
        """Return columns with missing or non-finite values in bounded discovery data."""
        observed: set[int] = set()
        for index, name in enumerate(frame.columns):
            series = frame[name]
            if series.isna().any():
                observed.add(index)
                continue
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                values = pd.to_numeric(series, errors="coerce").to_numpy(
                    dtype=np.float64,
                    copy=False,
                )
                if not np.isfinite(values).all():
                    observed.add(index)
        return observed

    @staticmethod
    def _prune_uninformative_missing_flags(
        specs: list[dict[str, Any]],
        observed_missing_inputs: set[int],
    ) -> tuple[list[dict[str, Any]], int]:
        kept: list[dict[str, Any]] = []
        removed = 0
        for spec in specs:
            is_missing_flag = str(spec.get("operator")) == "missing_flag"
            inputs = list(spec.get("inputs", ()))
            if (
                is_missing_flag
                and len(inputs) == 1
                and int(inputs[0]) not in observed_missing_inputs
            ):
                removed += 1
                continue
            kept.append(spec)
        return kept, removed

    def _candidate_plan(
        self,
        frame: pd.DataFrame,
        y: Any,
    ) -> tuple[list[dict[str, Any]], list[TemporalGroup]]:
        names = [str(c) for c in frame.columns]
        if _native is not None:
            raw = _native.plan_feature_specs(names, self.roles_, self.unique_counts_, len(frame))
            specs = json.loads(raw)
        else:
            specs = _reference.plan_feature_specs(
                names, self.roles_, self.unique_counts_, len(frame)
            )
        business_specs = plan_business_features(
            names,
            self.roles_,
            self.unique_counts_,
            len(frame),
        )
        business_window_specs, covered_temporal_series = (
            plan_business_window_features(
                names,
                self.roles_,
                self.unique_counts_,
                len(frame),
            )
        )
        specs.extend(business_specs)
        specs.extend(business_window_specs)
        specs.extend(plan_window_features(names))
        specs = self._dedupe_specs(specs)
        temporal_groups = [
            group
            for group in detect_temporal_groups(names)
            if group.name not in covered_temporal_series
        ]
        self.business_semantics_ = business_semantic_summary(names, self.roles_)
        self.business_semantics_["planned_business_features"] = (
            len(business_specs) + len(business_window_specs)
        )
        self.business_semantics_["planned_business_window_features"] = len(
            business_window_specs
        )
        self.business_semantics_["covered_temporal_series"] = sorted(
            covered_temporal_series
        )
        self.business_semantics_["planned_business_relations"] = sorted(
            {
                str(spec.get("business_relation"))
                for spec in business_specs + business_window_specs
                if spec.get("business_relation")
            }
        )

        context = build_context(
            rows=len(frame),
            roles=self.roles_,
            temporal_groups=temporal_groups,
            feature_budget=self.max_features or self.auto_config_.max_features,
            target_available=y is not None,
        )
        directive = request_directive(self.planner, context, self.planner_callback)
        specs = apply_directive(specs, directive)
        temporal_groups = apply_series_directive(temporal_groups, directive)

        observed_missing_inputs = self._observed_missing_inputs(frame)
        specs, pruned_missing = self._prune_uninformative_missing_flags(
            specs,
            observed_missing_inputs,
        )
        self.planner_pruned_missing_flags_ = int(pruned_missing)
        self.planner_observed_missing_inputs_ = sorted(observed_missing_inputs)

        self.fallback_plan_used_ = False
        if not specs and not temporal_groups and names:
            specs = self._fallback_identity_specs(names)
            self.fallback_plan_used_ = bool(specs)
        self.planner_context_ = context.as_dict()
        self.planner_directive_ = directive
        return specs, temporal_groups

    def _resolve_backend(
        self, rows: int, candidate_count: int
    ) -> tuple[str, str | None, str]:
        if _native is None:
            return "python", None, "native extension unavailable; Python reference fallback"
        if self.backend == "python":
            return "python", None, "explicit Python reference backend"
        if self.backend not in {"auto", "rust", "gpu"}:
            raise ValueError("backend must be auto, rust, gpu, or python")
        if self.backend == "rust":
            return "rust", None, "explicit Rust CPU backend"

        gpu_ok, gpu_name, gpu_backend, gpu_reason = _native.gpu_info()
        work = rows * max(1, candidate_count)
        if self.backend == "gpu":
            if gpu_ok:
                return (
                    "rust",
                    gpu_name,
                    f"GPU discovered via {gpu_backend}; fused mixed/temporal plan selected Rust CPU",
                )
            return "rust", None, f"GPU unavailable ({gpu_reason}); resilient Rust CPU fallback"
        if gpu_ok and work >= self.auto_config_.gpu_min_cells:
            return (
                "rust",
                gpu_name,
                f"GPU discovered via {gpu_backend}; planner kept fused feature graph on Rust CPU",
            )
        reason = "automatic planner selected Rust CPU"
        if not gpu_ok:
            reason += f"; GPU probe: {gpu_reason}"
        return "rust", None, reason

    def _execute_matrix(
        self,
        matrix: np.ndarray,
        specs: list[dict[str, Any]],
        temporal_groups: list[TemporalGroup],
    ) -> tuple[np.ndarray, list[str]]:
        if specs:
            if self.backend_ == "rust" and _native is not None:
                try:
                    regular = np.asarray(_native.transform_cpu(matrix, json.dumps(specs)))
                except Exception as exc:  # pragma: no cover
                    self.backend_reason_ = f"Rust execution failed ({exc}); Python CPU fallback"
                    self.backend_ = "python"
                    regular = _reference.transform_reference(matrix, specs)
            else:
                regular = _reference.transform_reference(matrix, specs)
        else:
            regular = np.empty((matrix.shape[0], 0), dtype=np.float64)

        if temporal_groups:
            if (
                self.backend_ == "rust"
                and _native is not None
                and hasattr(_native, "transform_temporal_cpu")
            ):
                try:
                    temporal = np.asarray(
                        _native.transform_temporal_cpu(
                            matrix,
                            json.dumps([group.as_dict() for group in temporal_groups]),
                        )
                    )
                except Exception as exc:  # pragma: no cover
                    self.backend_reason_ = (
                        f"Rust temporal execution failed ({exc}); Python temporal fallback"
                    )
                    temporal = transform_temporal_reference(matrix, temporal_groups)
            else:
                temporal = transform_temporal_reference(matrix, temporal_groups)
        else:
            temporal = np.empty((matrix.shape[0], 0), dtype=np.float64)

        names = [str(spec["name"]) for spec in specs] + temporal_feature_names(
            temporal_groups
        )
        if regular.shape[1] and temporal.shape[1]:
            return np.column_stack((regular, temporal)), names
        if regular.shape[1]:
            return regular, names
        return temporal, names

    def _estimate_options(
        self,
        calibration_matrix: np.ndarray,
        total_rows: int,
        specs: list[dict[str, Any]],
        temporal_groups: list[TemporalGroup],
        *,
        supervised: bool,
        calibration_y: np.ndarray | None = None,
    ) -> list[PlanEstimate]:
        rows = total_rows
        calibration_rows = calibration_matrix.shape[0]
        estimates: list[PlanEstimate] = []

        for effort in ("fast", "balanced", "full"):
            policy = policy_for(effort)
            candidate_specs = specs[: policy.candidate_cap]
            groups = temporal_groups[: policy.temporal_group_cap]
            temporal_count = len(groups) * len(TEMPORAL_METRICS)
            final_count = min(
                self.max_features or policy.output_cap,
                policy.output_cap,
                len(candidate_specs) + temporal_count,
            )

            t0 = time.perf_counter()
            calibration_output, calibration_names = self._execute_matrix(
                calibration_matrix, candidate_specs, groups
            )
            elapsed = max(time.perf_counter() - t0, 1e-6)
            candidate_count = max(len(candidate_specs) + temporal_count, 1)

            quality_elapsed = 0.0
            quality_probe_features = 0
            if (
                supervised
                and calibration_y is not None
                and calibration_output.shape[1]
                and len(np.unique(calibration_y)) == 2
            ):
                quality_probe_features = min(64, calibration_output.shape[1])
                t_quality = time.perf_counter()
                probe_kinds = [
                    str(spec["output_kind"]) for spec in candidate_specs
                ] + ["numeric"] * temporal_count
                rank_binary_features(
                    calibration_output[:, :quality_probe_features],
                    calibration_y,
                    calibration_names[:quality_probe_features],
                    discrete=[
                        kind == "category_code"
                        for kind in probe_kinds[:quality_probe_features]
                    ],
                    folds=3,
                    random_state=self.random_state,
                )
                quality_elapsed = max(time.perf_counter() - t_quality, 1e-6)

            if supervised:
                discovery_rows = min(rows, policy.discovery_rows)
                discovery_scale = discovery_rows / max(calibration_rows, 1)
                final_scale = final_count / candidate_count
                full_scale = rows / max(calibration_rows, 1)
                generation_estimate = elapsed * (
                    discovery_scale + full_scale * final_scale
                )
                if quality_probe_features:
                    quality_scale = (
                        discovery_scale * candidate_count / quality_probe_features
                    )
                    quality_estimate = quality_elapsed * quality_scale
                else:
                    quality_estimate = 0.0
                estimated = generation_estimate + quality_estimate
            else:
                final_scale = final_count / candidate_count
                estimated = (
                    elapsed
                    * rows
                    / max(calibration_rows, 1)
                    * final_scale
                )

            estimated *= 1.15
            output_bytes = int(rows * final_count * 8)
            discovery_rows = (
                min(rows, policy.discovery_rows) if supervised else calibration_rows
            )
            discovery_bytes = int(discovery_rows * candidate_count * 8)
            chunk_bytes = min(
                64 * 1024**2,
                int(rows * max(calibration_matrix.shape[1], 1) * 8),
            )
            peak_bytes = max(output_bytes, discovery_bytes, chunk_bytes)

            estimates.append(
                PlanEstimate(
                    effort=effort,
                    generated_features=final_count,
                    temporal_groups=len(groups),
                    estimated_seconds=float(estimated),
                    estimated_output_bytes=output_bytes,
                    estimated_peak_bytes=peak_bytes,
                    calibration_rows=calibration_rows,
                    calibration_seconds=float(elapsed),
                )
            )
        return estimates

    def _prepare(
        self, frame: pd.DataFrame, y: Any
    ) -> tuple[list[dict[str, Any]], list[TemporalGroup], ExecutionPreview]:
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = len(frame.columns)
        self.roles_, self.unique_counts_ = self._infer(frame)
        self.auto_config_ = _reference.AutoConfig.resolve(len(frame), len(frame.columns))
        specs, temporal_groups = self._candidate_plan(frame, y)
        # Keep the planner-complete graph before effort/policy truncation. This
        # is used only for diagnostics and fused scale benchmarks; ordinary
        # fit/transform still obey the selected execution policy.
        self.planner_candidate_feature_specs_ = [dict(spec) for spec in specs]
        self.planner_candidate_temporal_groups_ = list(temporal_groups)
        self.planner_candidate_generated_feature_names_ = [
            str(spec["name"]) for spec in specs
        ] + temporal_feature_names(temporal_groups)

        candidate_count = len(specs) + len(temporal_groups) * len(TEMPORAL_METRICS)
        self.backend_, self.device_, self.backend_reason_ = self._resolve_backend(
            len(frame), candidate_count
        )

        calibration_rows = min(len(frame), 2_048)
        calibration_y = None
        if y is not None:
            y_arr = np.asarray(y)
            if len(y_arr) != len(frame):
                raise ValueError("X and y must contain the same number of rows")
            if len(np.unique(y_arr)) == 2:
                calibration_idx = stratified_sample_indices(
                    y_arr, calibration_rows, random_state=self.random_state
                )
            else:
                calibration_idx = np.arange(calibration_rows)
            calibration_frame = frame.iloc[calibration_idx]
            calibration_y = y_arr[calibration_idx]
        else:
            calibration_frame = frame.iloc[:calibration_rows]

        calibration_matrix = _reference._matrix_only(calibration_frame)
        estimates = self._estimate_options(
            calibration_matrix,
            len(frame),
            specs,
            temporal_groups,
            supervised=y is not None and self.quality_filter,
            calibration_y=calibration_y,
        )
        selected_effort, reason = choose_effort(
            estimates, self.effort, self.max_wait_seconds, self.max_memory_mb
        )
        if "exceeds the time budget" in reason:
            warnings.warn(reason, RuntimeWarning, stacklevel=2)
        elif self.effort == "auto" and selected_effort != "full":
            chosen = next(
                estimate for estimate in estimates if estimate.effort == selected_effort
            )
            full = next(estimate for estimate in estimates if estimate.effort == "full")
            warnings.warn(
                "ace-featureEng reduced discovery effort automatically from full to "
                f"{selected_effort} to respect the configured resource budget "
                f"(selected ~{chosen.estimated_seconds:.2f}s/"
                f"{chosen.estimated_peak_mb:.1f}MB vs full "
                f"~{full.estimated_seconds:.2f}s/{full.estimated_peak_mb:.1f}MB). "
                "Call preview() to compare plans or set effort='full' explicitly "
                "after reviewing the trade-off.",
                RuntimeWarning,
                stacklevel=2,
            )

        preview = ExecutionPreview(
            rows=len(frame),
            input_features=len(frame.columns),
            selected_effort=selected_effort,
            budget_seconds=self.max_wait_seconds,
            budget_memory_mb=self.max_memory_mb,
            options=tuple(estimates),
            reason=reason,
        )
        policy = policy_for(selected_effort)
        return (
            specs[: policy.candidate_cap],
            temporal_groups[: policy.temporal_group_cap],
            preview,
        )

    def preview(self, X: pd.DataFrame, y: Any = None) -> ExecutionPreview:
        frame = pd.DataFrame(X).copy(deep=False)
        temp = AceFeatureEngineer(
            backend=self.backend,
            effort=self.effort,
            max_wait_seconds=self.max_wait_seconds,
            max_memory_mb=self.max_memory_mb,
            max_features=self.max_features,
            keep_original=self.keep_original,
            output=self.output,
            quality_filter=self.quality_filter,
            planner=self.planner,
            planner_callback=self.planner_callback,
            random_state=self.random_state,
        )
        _, _, preview = temp._prepare(frame, y)
        return preview

    def fit(self, X: pd.DataFrame, y: Any = None):
        fit_started = time.perf_counter()
        frame = pd.DataFrame(X).copy(deep=False)
        prepare_started = time.perf_counter()
        specs, temporal_groups, preview = self._prepare(frame, y)
        prepare_seconds = time.perf_counter() - prepare_started
        discovery_encode_seconds = 0.0
        discovery_generate_seconds = 0.0
        quality_rank_seconds = 0.0
        self.execution_preview_ = preview
        self.effort_ = preview.selected_effort
        policy = policy_for(self.effort_)
        final_cap = min(self.max_features or policy.output_cap, policy.output_cap)

        all_temporal_names = temporal_feature_names(temporal_groups)
        self.candidate_feature_specs_ = list(
            getattr(self, "planner_candidate_feature_specs_", specs)
        )
        self.candidate_temporal_groups_ = list(
            getattr(self, "planner_candidate_temporal_groups_", temporal_groups)
        )
        candidate_temporal_names = temporal_feature_names(
            self.candidate_temporal_groups_
        )
        self.candidate_temporal_output_indices_ = list(
            range(len(candidate_temporal_names))
        )
        self.candidate_generated_feature_names_ = list(
            getattr(
                self,
                "planner_candidate_generated_feature_names_",
                [str(spec["name"]) for spec in self.candidate_feature_specs_]
                + candidate_temporal_names,
            )
        )
        self.feature_quality_: list[dict[str, Any]] = []

        if y is not None and self.quality_filter and len(np.unique(np.asarray(y))) == 2:
            y_arr = np.asarray(y)
            sample_idx = stratified_sample_indices(
                y_arr,
                min(policy.discovery_rows, len(frame)),
                random_state=self.random_state,
            )
            t_stage = time.perf_counter()
            discovery_matrix = _reference._matrix_only(frame.iloc[sample_idx])
            discovery_encode_seconds = time.perf_counter() - t_stage
            t_stage = time.perf_counter()
            discovered, discovered_names = self._execute_matrix(
                discovery_matrix, specs, temporal_groups
            )
            discovery_generate_seconds = time.perf_counter() - t_stage
            output_kinds = [str(spec["output_kind"]) for spec in specs] + [
                "numeric"
            ] * len(all_temporal_names)
            t_stage = time.perf_counter()
            quality = rank_binary_features(
                discovered,
                y_arr[sample_idx],
                discovered_names,
                discrete=[kind == "category_code" for kind in output_kinds],
                folds=3,
                random_state=self.random_state,
            )
            quality_rank_seconds = time.perf_counter() - t_stage
            ranked_full = [item.index for item in quality]
            self.feature_quality_ = [item.as_dict() for item in quality]
            selection_specs = list(specs) + [
                {
                    "family": "temporal_series",
                    "inputs": list(
                        temporal_groups[
                            min(
                                index // max(len(TEMPORAL_METRICS), 1),
                                max(len(temporal_groups) - 1, 0),
                            )
                        ].inputs
                    ) if temporal_groups else [],
                }
                for index in range(len(all_temporal_names))
            ]
            selected_order = select_complementary_features(
                discovered,
                quality,
                selection_specs,
                max_keep=final_cap,
            )
            selected = set(selected_order)
            for index in ranked_full:
                if len(selected) >= final_cap:
                    break
                if index not in selected:
                    selected.add(index)
                    selected_order.append(index)
            for index in range(len(discovered_names)):
                if len(selected) >= min(final_cap, 8):
                    break
                if index not in selected:
                    selected.add(index)
                    selected_order.append(index)
            selected_order = [
                i for i in range(len(discovered_names)) if i in selected
            ]
        else:
            discovered_names = [str(spec["name"]) for spec in specs] + all_temporal_names
            selected_order = list(range(min(final_cap, len(discovered_names))))

        regular_count = len(specs)
        selected_regular = [i for i in selected_order if i < regular_count]
        selected_temporal = [
            i - regular_count for i in selected_order if i >= regular_count
        ]

        self.feature_specs_ = [specs[i] for i in selected_regular]
        self.temporal_groups_ = temporal_groups
        self.temporal_output_indices_ = selected_temporal
        self.temporal_output_names_ = [
            all_temporal_names[i] for i in selected_temporal
        ]
        self.generated_feature_names_ = [
            str(spec["name"]) for spec in self.feature_specs_
        ] + self.temporal_output_names_

        calibration_rows = min(len(frame), 2_048)
        t_stage = time.perf_counter()
        calibration_matrix = _reference._matrix_only(
            frame.iloc[:calibration_rows]
        )
        calibration_encode_seconds = time.perf_counter() - t_stage
        t0 = time.perf_counter()
        self._execute_selected(calibration_matrix)
        elapsed = max(time.perf_counter() - t0, 1e-6)
        self.transform_seconds_per_row_ = elapsed / max(calibration_rows, 1)
        self.transform_calibration_rows_ = calibration_rows
        self.transform_calibration_seconds_ = elapsed
        self.fit_timings_ = {
            "prepare": float(prepare_seconds),
            "discovery_encode": float(discovery_encode_seconds),
            "discovery_generate": float(discovery_generate_seconds),
            "quality_rank": float(quality_rank_seconds),
            "calibration_encode": float(calibration_encode_seconds),
            "calibration_execute": float(elapsed),
            "total": float(time.perf_counter() - fit_started),
        }
        return self

    def _execute_selected(self, matrix: np.ndarray) -> np.ndarray:
        if self.feature_specs_:
            if self.backend_ == "rust" and _native is not None:
                try:
                    regular = np.asarray(
                        _native.transform_cpu(
                            matrix, json.dumps(self.feature_specs_)
                        )
                    )
                except Exception as exc:  # pragma: no cover
                    self.backend_reason_ = (
                        f"Rust execution failed ({exc}); Python CPU fallback"
                    )
                    self.backend_ = "python"
                    regular = _reference.transform_reference(
                        matrix, self.feature_specs_
                    )
            else:
                regular = _reference.transform_reference(
                    matrix, self.feature_specs_
                )
        else:
            regular = np.empty((matrix.shape[0], 0), dtype=np.float64)

        if self.temporal_groups_ and self.temporal_output_indices_:
            if (
                self.backend_ == "rust"
                and _native is not None
                and hasattr(_native, "transform_temporal_cpu")
            ):
                try:
                    temporal_all = np.asarray(
                        _native.transform_temporal_cpu(
                            matrix,
                            json.dumps(
                                [
                                    group.as_dict()
                                    for group in self.temporal_groups_
                                ]
                            ),
                        )
                    )
                except Exception as exc:  # pragma: no cover
                    self.backend_reason_ = (
                        f"Rust temporal execution failed ({exc}); Python temporal fallback"
                    )
                    temporal_all = transform_temporal_reference(
                        matrix, self.temporal_groups_
                    )
            else:
                temporal_all = transform_temporal_reference(
                    matrix, self.temporal_groups_
                )
            temporal = temporal_all[:, self.temporal_output_indices_]
        else:
            temporal = np.empty((matrix.shape[0], 0), dtype=np.float64)

        if regular.shape[1] and temporal.shape[1]:
            return np.column_stack((regular, temporal))
        return regular if regular.shape[1] else temporal

    def estimate_transform(self, rows: int) -> dict[str, float | int]:
        if not hasattr(self, "transform_seconds_per_row_"):
            raise RuntimeError(
                "AceFeatureEngineer must be fitted before estimating transform"
            )
        rows = int(rows)
        seconds = self.transform_seconds_per_row_ * max(rows, 0) * 1.15
        output_bytes = max(rows, 0) * len(self.generated_feature_names_) * 8
        chunk_bytes = min(
            64 * 1024**2,
            int(rows * max(self.n_features_in_, 1) * 8),
        )
        peak_bytes = output_bytes + chunk_bytes
        return {
            "rows": rows,
            "generated_features": len(self.generated_feature_names_),
            "estimated_seconds": float(seconds),
            "estimated_output_mb": output_bytes / (1024**2),
            "estimated_peak_mb": peak_bytes / (1024**2),
        }

    def _enforce_transform_budget(
        self, rows: int, *, streaming: bool = False
    ) -> None:
        estimate = self.estimate_transform(rows)
        too_slow = (
            self.effort == "auto"
            and self.max_wait_seconds is not None
            and float(estimate["estimated_seconds"]) > self.max_wait_seconds
        )
        too_large = (
            not streaming
            and self.max_memory_mb is not None
            and float(estimate["estimated_peak_mb"]) > self.max_memory_mb
        )
        if too_slow or too_large:
            from .budget import ComputationBudgetExceeded

            mode = "streaming" if streaming else "in-memory"
            raise ComputationBudgetExceeded(
                f"Selected {mode} transform is estimated at "
                f"{estimate['estimated_seconds']:.2f}s and "
                f"{estimate['estimated_peak_mb']:.1f}MB peak for {rows:,} rows. "
                "Refit with effort='fast' or fewer max_features, increase "
                "max_wait_seconds/max_memory_mb, or call estimate_transform() first."
            )

    @staticmethod
    def _as_fast_category(values: pd.Series) -> pd.Categorical:
        array = values.to_numpy(dtype=np.float64, copy=False)
        codes, uniques = pd.factorize(
            array,
            sort=False,
            use_na_sentinel=True,
        )
        categories = np.asarray(uniques)
        if categories.size and np.all(np.isfinite(categories)):
            rounded = np.rint(categories)
            if np.all(np.abs(categories - rounded) <= 1e-12):
                categories = rounded.astype(np.int64)
        return pd.Categorical.from_codes(
            codes.astype(np.intp, copy=False),
            categories=categories,
        )

    def transform(self, X: pd.DataFrame):
        transform_started = time.perf_counter()
        if not hasattr(self, "feature_specs_"):
            raise RuntimeError(
                "AceFeatureEngineer must be fitted before transform"
            )
        frame = pd.DataFrame(X).copy(deep=False)
        missing = [c for c in self.feature_names_in_ if c not in frame.columns]
        if missing:
            raise ValueError(f"Missing columns at transform: {missing[:5]}")
        frame = frame.loc[:, self.feature_names_in_]
        self._enforce_transform_budget(len(frame))

        generated_width = len(self.generated_feature_names_)
        generated = np.empty((len(frame), generated_width), dtype=np.float64)
        encode_seconds = 0.0
        execute_seconds = 0.0
        bytes_per_row = max(8 * len(frame.columns), 8)
        chunk_rows = int(
            np.clip(
                (64 * 1024**2) // bytes_per_row,
                2_048,
                131_072,
            )
        )

        input_matrix_bytes = len(frame) * len(frame.columns) * 8
        output_matrix_bytes = len(frame) * max(generated_width, 1) * 8
        if self.max_memory_mb is None:
            full_encode_budget = 256 * 1024**2
        else:
            configured_bytes = int(self.max_memory_mb * 1024**2)
            full_encode_budget = min(
                256 * 1024**2,
                max(0, configured_bytes - output_matrix_bytes),
            )
        encode_once = (
            input_matrix_bytes <= full_encode_budget
            and input_matrix_bytes > 0
        )

        full_matrix = None
        if encode_once:
            t_stage = time.perf_counter()
            full_matrix = _reference._matrix_only(frame)
            encode_seconds = time.perf_counter() - t_stage

        for start in range(0, len(frame), chunk_rows):
            stop = min(start + chunk_rows, len(frame))
            if full_matrix is None:
                t_stage = time.perf_counter()
                matrix = _reference._matrix_only(frame.iloc[start:stop])
                encode_seconds += time.perf_counter() - t_stage
            else:
                matrix = full_matrix[start:stop]
            t_stage = time.perf_counter()
            generated[start:stop] = self._execute_selected(matrix)
            execute_seconds += time.perf_counter() - t_stage

        assembly_started = time.perf_counter()
        categorical_outputs = {
            str(spec["name"])
            for spec in self.feature_specs_
            if spec["output_kind"] in {"category_code", "flag"}
        }
        generated_columns: dict[str, Any] = {}
        for position, name in enumerate(self.generated_feature_names_):
            column = generated[:, position]
            if name in categorical_outputs:
                generated_columns[name] = self._as_fast_category(
                    pd.Series(column, copy=False)
                )
            else:
                generated_columns[name] = column

        generated_frame = pd.DataFrame(
            generated_columns,
            index=frame.index,
            copy=False,
        )
        result = (
            pd.concat([frame, generated_frame], axis=1, copy=False)
            if self.keep_original
            else generated_frame
        )
        assembly_seconds = time.perf_counter() - assembly_started
        self.last_transform_timings_ = {
            "encode": float(encode_seconds),
            "execute": float(execute_seconds),
            "assembly": float(assembly_seconds),
            "total": float(time.perf_counter() - transform_started),
            "rows": int(len(frame)),
            "chunks": int((len(frame) + chunk_rows - 1) // chunk_rows) if len(frame) else 0,
            "encode_once": bool(encode_once),
            "input_matrix_mb": float(input_matrix_bytes / (1024**2)),
        }
        return result if self.output == "pandas" else result.to_numpy()

    def _native_payload(self, *, candidate_graph: bool = False) -> str:
        if not hasattr(self, "feature_specs_"):
            raise RuntimeError(
                "AceFeatureEngineer must be fitted before native export"
            )
        if candidate_graph:
            specs = getattr(self, "candidate_feature_specs_", self.feature_specs_)
            groups = getattr(self, "candidate_temporal_groups_", self.temporal_groups_)
            selected_temporal = getattr(
                self,
                "candidate_temporal_output_indices_",
                self.temporal_output_indices_,
            )
            generated_names = getattr(
                self,
                "candidate_generated_feature_names_",
                self.generated_feature_names_,
            )
        else:
            specs = self.feature_specs_
            groups = self.temporal_groups_
            selected_temporal = self.temporal_output_indices_
            generated_names = self.generated_feature_names_
        return json.dumps(
            {
                "expected_names": [str(name) for name in self.feature_names_in_],
                "specs": specs,
                "groups": [group.as_dict() for group in groups],
                "selected_temporal": selected_temporal,
                "generated_names": generated_names,
                "keep_original": self.keep_original,
            }
        )

    def transform_arrow(self, table: Any):
        """Transform any Arrow C-stream compatible table without pandas materialization."""
        if _native is None or not hasattr(_native, "transform_arrow"):
            raise RuntimeError(
                "Arrow-native execution requires the compiled ace-featureEng Rust extension"
            )
        try:
            rows = len(table)
        except Exception:
            rows = None
        if rows is not None:
            self._enforce_transform_budget(int(rows))
        recipe = self._native_payload()
        return _native.transform_arrow(table, recipe)

    def transform_stream(self, batches: Any):
        """Yield transformed Arrow C-stream batches with bounded memory.

        Each input item must expose the Arrow C stream interface. The engine
        processes and releases one item at a time; it never concatenates the
        source or materializes the full transformed dataset.
        """
        if not hasattr(self, "feature_specs_"):
            raise RuntimeError(
                "AceFeatureEngineer must be fitted before transform_stream"
            )
        for batch in batches:
            yield self.transform_arrow(batch)

    def virtual_feature_graph(
        self,
        *,
        target_rows: int | None = None,
        candidate_graph: bool = True,
        dictionary_limit: int = 4096,
    ) -> dict[str, Any]:
        """Compile a late-materialized execution view without allocating outputs."""
        from .virtual import compile_virtual_graph

        if not hasattr(self, "feature_specs_"):
            raise RuntimeError(
                "AceFeatureEngineer must be fitted before compiling a virtual graph"
            )
        specs = (
            list(getattr(self, "candidate_feature_specs_", ()) or ())
            if candidate_graph
            else list(self.feature_specs_)
        )
        if not specs:
            specs = list(self.feature_specs_)
        graph = compile_virtual_graph(
            specs,
            unique_counts=getattr(self, "unique_counts_", ()),
            source_columns=int(self.n_features_in_),
            dictionary_limit=int(dictionary_limit),
        )
        result = graph.as_dict(target_rows=target_rows)
        result["candidate_graph"] = bool(candidate_graph)
        result["materialized"] = False
        return result

    def benchmark_virtual_candidate_kernel_arrow(
        self,
        table: Any,
        *,
        target_rows: int = 1_000_000_000,
        target_columns: int = 500,
        probe_rows: int = 1_000_000,
        execute_if_estimated_under: float = 10.0,
        dictionary_limit: int = 4096,
    ) -> dict[str, Any]:
        """Benchmark only candidate work that cannot be eliminated algebraically.

        Identity and strictly monotonic unary transforms remain symbolic during
        rank-based discovery. They are materialized only if they survive
        selection or a downstream consumer explicitly requests their values.
        """
        from .virtual import compile_virtual_graph

        if _native is None or not hasattr(_native, "benchmark_arrow_kernel"):
            raise RuntimeError(
                "Virtual candidate benchmarking requires the compiled "
                "ace-featureEng Rust extension"
            )
        specs = list(
            getattr(self, "candidate_feature_specs_", self.feature_specs_)
        )
        groups = list(
            getattr(self, "candidate_temporal_groups_", self.temporal_groups_)
        )
        selected_temporal = list(
            getattr(
                self,
                "candidate_temporal_output_indices_",
                self.temporal_output_indices_,
            )
        )
        graph = compile_virtual_graph(
            specs,
            unique_counts=getattr(self, "unique_counts_", ()),
            source_columns=int(self.n_features_in_),
            dictionary_limit=int(dictionary_limit),
        )
        physical_specs = [
            specs[index] for index in graph.physical_discovery_indices
        ]
        all_temporal_names = temporal_feature_names(groups)
        temporal_names = [
            all_temporal_names[index]
            for index in selected_temporal
            if 0 <= index < len(all_temporal_names)
        ]
        generated_names = [
            str(spec["name"]) for spec in physical_specs
        ] + temporal_names

        graph_info = graph.as_dict(target_rows=int(target_rows))
        logical_generated = len(specs) + len(selected_temporal)
        physical_generated = len(physical_specs) + len(selected_temporal)

        if physical_generated == 0:
            return {
                "backend": "virtual-feature-graph",
                "target_shape": [int(target_rows), int(target_columns)],
                "candidate_graph": True,
                "materialized_target": False,
                "materialized_derived_output": False,
                "estimated_target_seconds": 0.0,
                "measured_target_seconds": 0.0,
                "logical_generated_features": logical_generated,
                "physical_generated_features": 0,
                "virtualized_features": graph_info["virtualized_features"],
                "virtualized_fraction": graph_info["virtualized_fraction"],
                "virtual_graph": graph_info,
            }

        recipe = json.dumps(
            {
                "expected_names": [
                    str(name) for name in self.feature_names_in_
                ],
                "specs": physical_specs,
                "groups": [group.as_dict() for group in groups],
                "selected_temporal": selected_temporal,
                "generated_names": generated_names,
                "keep_original": False,
            }
        )
        result = json.loads(
            _native.benchmark_arrow_kernel(
                table,
                recipe,
                int(target_rows),
                int(target_columns),
                int(probe_rows),
                float(execute_if_estimated_under),
            )
        )
        result["backend"] = "virtual-feature-graph"
        result["target_shape"] = [int(target_rows), int(target_columns)]
        result["candidate_graph"] = True
        result["materialized_target"] = False
        result["materialized_derived_output"] = False
        result["logical_generated_features"] = logical_generated
        result["physical_generated_features"] = physical_generated
        result["virtualized_features"] = graph_info["virtualized_features"]
        result["virtualized_fraction"] = graph_info["virtualized_fraction"]
        result["virtual_graph"] = graph_info
        return result

    def benchmark_candidate_kernel_arrow(
        self,
        table: Any,
        *,
        target_rows: int = 1_000_000_000,
        target_columns: int = 500,
        probe_rows: int = 1_000_000,
        execute_if_estimated_under: float = 10.0,
    ) -> dict[str, Any]:
        """Benchmark every variable in the complete planned candidate graph.

        Values are evaluated by the fused Rust reducer without materializing a
        target-size derived-feature matrix.
        """
        if _native is None or not hasattr(_native, "benchmark_arrow_kernel"):
            raise RuntimeError(
                "Fused Arrow kernel benchmarking requires the compiled "
                "ace-featureEng Rust extension"
            )
        recipe = self._native_payload(candidate_graph=True)
        result = json.loads(
            _native.benchmark_arrow_kernel(
                table,
                recipe,
                int(target_rows),
                int(target_columns),
                int(probe_rows),
                float(execute_if_estimated_under),
            )
        )
        result["backend"] = "rust-arrow-fused-candidate-graph"
        result["target_shape"] = [int(target_rows), int(target_columns)]
        result["materialized_target"] = False
        result["materialized_derived_output"] = False
        result["candidate_graph"] = True
        return result

    def benchmark_kernel_arrow(
        self,
        table: Any,
        *,
        target_rows: int = 1_000_000_000,
        target_columns: int = 500,
        probe_rows: int = 1_000_000,
        execute_if_estimated_under: float = 10.0,
    ) -> dict[str, Any]:
        """Benchmark fused derived-variable calculation without output materialization.

        Every generated value is evaluated by the Rust feature graph and consumed
        immediately by a checksum reducer. This measures arithmetic throughput
        independently from the physical cost of writing a potentially terabyte-
        scale feature matrix.
        """
        if _native is None or not hasattr(_native, "benchmark_arrow_kernel"):
            raise RuntimeError(
                "Fused Arrow kernel benchmarking requires the compiled "
                "ace-featureEng Rust extension"
            )
        recipe = self._native_payload()
        result = json.loads(
            _native.benchmark_arrow_kernel(
                table,
                recipe,
                int(target_rows),
                int(target_columns),
                int(probe_rows),
                float(execute_if_estimated_under),
            )
        )
        result["backend"] = "rust-arrow-fused-kernel"
        result["target_shape"] = [int(target_rows), int(target_columns)]
        result["materialized_target"] = False
        result["materialized_derived_output"] = False
        return result

    def benchmark_scale_arrow(
        self,
        table: Any,
        *,
        target_rows: int = 1_000_000_000,
        target_columns: int = 500,
        probe_rows: int = 1_000_000,
        execute_if_estimated_under: float = 10.0,
    ) -> dict[str, Any]:
        """Calibrate and optionally execute a logical billion-row Arrow benchmark.

        The input Arrow buffers are reused without materializing the target-size
        dataset. Rust autotunes record-batch size on a bounded probe,
        extrapolates target latency, and only executes the full logical target
        when the estimate is below execute_if_estimated_under.
        """
        if _native is None or not hasattr(_native, "benchmark_arrow_scale"):
            raise RuntimeError(
                "Billion-scale Arrow benchmarking requires the compiled "
                "ace-featureEng Rust extension"
            )
        recipe = self._native_payload()
        result = json.loads(
            _native.benchmark_arrow_scale(
                table,
                recipe,
                int(target_rows),
                int(target_columns),
                int(probe_rows),
                float(execute_if_estimated_under),
            )
        )
        result["backend"] = "rust-arrow-zero-copy"
        result["target_shape"] = [int(target_rows), int(target_columns)]
        result["materialized_target"] = False
        return result

    def parquet_info(self, path: str) -> dict[str, Any]:
        """Read only Parquet metadata; no feature columns are decoded."""
        if _native is None or not hasattr(_native, "parquet_info"):
            raise RuntimeError(
                "Parquet-native execution requires the compiled ace-featureEng Rust extension"
            )
        return json.loads(_native.parquet_info(str(path)))

    def estimate_parquet(self, path: str) -> dict[str, Any]:
        """Cheap compute-only estimate using Parquet footer metadata."""
        info = self.parquet_info(path)
        estimate = self.estimate_transform(int(info["rows"]))
        return {**info, **estimate, "includes_io": False}

    def preview_parquet(
        self, path: str, *, sample_rows: int = 2_048
    ) -> dict[str, Any]:
        """Calibrate projected Parquet scan + feature compute on a tiny sample."""
        if _native is None or not hasattr(_native, "calibrate_parquet"):
            raise RuntimeError(
                "Parquet-native execution requires the compiled ace-featureEng Rust extension"
            )

        recipe = self._native_payload()
        calibration = json.loads(
            _native.calibrate_parquet(
                str(path),
                recipe,
                int(sample_rows),
            )
        )
        sampled = max(int(calibration["sample_rows"]), 1)
        rows = int(calibration["rows"])
        estimated_seconds = (
            float(calibration["sample_seconds"]) * rows / sampled * 1.25
        )
        return {
            **calibration,
            "estimated_seconds": estimated_seconds,
            "generated_features": len(self.generated_feature_names_),
            "includes_input_scan": True,
            "includes_parquet_encode": True,
            "includes_output_filesystem_write": False,
            "estimate_safety_factor": 1.25,
        }

    def transform_parquet(
        self,
        input_path: str,
        output_path: str,
        *,
        batch_rows: int | None = None,
    ) -> dict[str, Any]:
        """Stream a fitted transform from Parquet to Parquet in bounded memory."""
        if _native is None or not hasattr(
            _native, "transform_parquet_to_file"
        ):
            raise RuntimeError(
                "Parquet-native execution requires the compiled ace-featureEng Rust extension"
            )

        preview = self.preview_parquet(input_path)
        rows = int(preview["rows"])
        if (
            self.effort == "auto"
            and self.max_wait_seconds is not None
            and float(preview["estimated_seconds"]) > self.max_wait_seconds
        ):
            from .budget import ComputationBudgetExceeded

            raise ComputationBudgetExceeded(
                "Projected Parquet scan + transform is estimated at "
                f"{preview['estimated_seconds']:.2f}s for {rows:,} rows, above the "
                f"{self.max_wait_seconds:.2f}s latency budget. Refit with effort='fast' "
                "or fewer max_features, increase max_wait_seconds, or inspect "
                "preview_parquet() and choose a different path."
            )

        if batch_rows is None:
            width = max(
                1,
                len(self.feature_names_in_)
                + len(self.generated_feature_names_),
            )
            row_bytes = max(8 * width, 8)
            budget_bytes = (
                64 * 1024**2
                if self.max_memory_mb is None
                else max(
                    4 * 1024**2,
                    int(self.max_memory_mb * 1024**2 * 0.25),
                )
            )
            target_bytes = min(64 * 1024**2, budget_bytes)
            batch_rows = int(
                np.clip(
                    target_bytes // row_bytes,
                    256,
                    65_536,
                )
            )

        recipe = self._native_payload()
        stats = json.loads(
            _native.transform_parquet_to_file(
                str(input_path),
                str(output_path),
                recipe,
                int(batch_rows),
            )
        )
        stats["estimated_seconds"] = preview["estimated_seconds"]
        stats["backend"] = "rust-arrow-parquet"
        return stats

    def get_feature_names_out(self, input_features=None):
        original = list(self.feature_names_in_) if self.keep_original else []
        return np.asarray(
            original + self.generated_feature_names_,
            dtype=object,
        )

    def feature_plan(self) -> pd.DataFrame:
        rows = [dict(spec) for spec in self.feature_specs_]
        selected_temporal = set(self.temporal_output_names_)
        for group in self.temporal_groups_:
            for metric in TEMPORAL_METRICS:
                name = f"{group.name}_{metric}"
                if name in selected_temporal:
                    rows.append(
                        {
                            "name": name,
                            "family": "temporal_series",
                            "operator": metric,
                            "inputs": list(group.inputs),
                            "depth": 1,
                            "estimated_cardinality": 0,
                            "output_kind": "numeric",
                            "priority": 12.0,
                        }
                    )
        return pd.DataFrame(rows)

    def diagnostics(self) -> dict[str, Any]:
        return {
            "backend": self.backend_,
            "device": self.device_,
            "reason": self.backend_reason_,
            "effort": self.effort_,
            "preview": self.execution_preview_.as_dict(),
            "roles": dict(
                zip(self.feature_names_in_, self.roles_, strict=True)
            ),
            "temporal_groups": [
                group.as_dict() for group in self.temporal_groups_
            ],
            "generated": len(self.generated_feature_names_),
            "candidate_generated": len(
                getattr(
                    self,
                    "candidate_generated_feature_names_",
                    self.generated_feature_names_,
                )
            ),
            "planner_pruned_missing_flags": int(
                getattr(self, "planner_pruned_missing_flags_", 0)
            ),
            "business_semantics": dict(
                getattr(self, "business_semantics_", {}) or {}
            ),
            "fallback_plan_used": bool(getattr(self, "fallback_plan_used_", False)),
            "config": self.auto_config_.__dict__,
            "quality": self.feature_quality_[:20],
        }


def make_risk_pipeline(
    estimator=None,
    *,
    feature_engineer: AceFeatureEngineer | None = None,
    varclus: bool = True,
):
    """Compose ace-featureEng -> ace-varclus -> estimator with sklearn Pipeline."""
    from sklearn.pipeline import Pipeline

    steps: list[tuple[str, Any]] = [
        ("features", feature_engineer or AceFeatureEngineer())
    ]
    if varclus:
        try:
            from varclus_ace import VarClusACE
        except ImportError as exc:
            raise ImportError(
                "ace-varclus is not installed. Install it from "
                "https://github.com/lucasacebedo/ace-varclus or call "
                "make_risk_pipeline(..., varclus=False)."
            ) from exc
        steps.append(("varclus", VarClusACE()))
    if estimator is not None:
        steps.append(("model", estimator))
    return Pipeline(steps)
