from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Effort = Literal["fast", "balanced", "full"]


class ComputationBudgetExceeded(RuntimeError):
    """Raised before expensive work when every safe plan exceeds the user budget."""


@dataclass(frozen=True)
class EffortPolicy:
    name: Effort
    candidate_cap: int
    output_cap: int
    temporal_group_cap: int
    discovery_rows: int


_POLICIES = {
    "fast": EffortPolicy("fast", 128, 64, 4, 4_096),
    "balanced": EffortPolicy("balanced", 384, 192, 12, 12_000),
    "full": EffortPolicy("full", 768, 384, 64, 32_000),
}


@dataclass(frozen=True)
class PlanEstimate:
    effort: Effort
    generated_features: int
    temporal_groups: int
    estimated_seconds: float
    estimated_output_bytes: int
    estimated_peak_bytes: int
    calibration_rows: int
    calibration_seconds: float

    @property
    def estimated_output_mb(self) -> float:
        return self.estimated_output_bytes / (1024**2)

    @property
    def estimated_peak_mb(self) -> float:
        return self.estimated_peak_bytes / (1024**2)

    def as_dict(self) -> dict[str, object]:
        return {
            "effort": self.effort,
            "generated_features": self.generated_features,
            "temporal_groups": self.temporal_groups,
            "estimated_seconds": self.estimated_seconds,
            "estimated_output_mb": self.estimated_output_mb,
            "estimated_peak_mb": self.estimated_peak_mb,
            "calibration_rows": self.calibration_rows,
            "calibration_seconds": self.calibration_seconds,
        }


@dataclass(frozen=True)
class ExecutionPreview:
    rows: int
    input_features: int
    selected_effort: Effort
    budget_seconds: float | None
    budget_memory_mb: float | None
    options: tuple[PlanEstimate, ...]
    reason: str

    def as_dict(self) -> dict[str, object]:
        return {
            "rows": self.rows,
            "input_features": self.input_features,
            "selected_effort": self.selected_effort,
            "budget_seconds": self.budget_seconds,
            "budget_memory_mb": self.budget_memory_mb,
            "reason": self.reason,
            "options": [option.as_dict() for option in self.options],
        }

    def __str__(self) -> str:
        chosen = next(option for option in self.options if option.effort == self.selected_effort)
        return (
            f"ace-featureEng preview: {self.selected_effort} | "
            f"~{chosen.estimated_seconds:.2f}s | "
            f"~{chosen.estimated_peak_mb:.1f}MB peak | "
            f"{chosen.generated_features} features. {self.reason}"
        )


def policy_for(effort: Effort) -> EffortPolicy:
    return _POLICIES[effort]


def choose_effort(
    estimates: list[PlanEstimate],
    requested: str,
    max_wait_seconds: float | None,
    max_memory_mb: float | None = None,
) -> tuple[Effort, str]:
    if requested not in {"auto", "fast", "balanced", "full"}:
        raise ValueError("effort must be auto, fast, balanced, or full")
    by_effort = {estimate.effort: estimate for estimate in estimates}
    memory_bytes = None if max_memory_mb is None else int(max_memory_mb * 1024**2)

    def fits(estimate: PlanEstimate) -> bool:
        time_ok = max_wait_seconds is None or estimate.estimated_seconds <= max_wait_seconds
        memory_ok = memory_bytes is None or estimate.estimated_peak_bytes <= memory_bytes
        return time_ok and memory_ok

    if requested != "auto":
        estimate = by_effort[requested]
        if memory_bytes is not None and estimate.estimated_peak_bytes > memory_bytes:
            raise ComputationBudgetExceeded(
                _budget_message(estimates, max_wait_seconds, max_memory_mb)
            )
        if max_wait_seconds is not None and estimate.estimated_seconds > max_wait_seconds:
            return requested, (
                f"explicit {requested} effort exceeds the time budget; "
                "the caller explicitly chose quality over automatic latency reduction"
            )
        return requested, f"explicit {requested} effort fits the configured safety budget"

    for effort in ("full", "balanced", "fast"):
        estimate = by_effort[effort]
        if fits(estimate):
            return effort, f"auto selected {effort}: richest plan inside time/memory budget"

    raise ComputationBudgetExceeded(_budget_message(estimates, max_wait_seconds, max_memory_mb))


def _budget_message(
    estimates: list[PlanEstimate],
    max_wait_seconds: float | None,
    max_memory_mb: float | None,
) -> str:
    fast = min(estimates, key=lambda x: x.estimated_seconds)
    constraints = []
    if max_wait_seconds is not None:
        constraints.append(f"time budget={max_wait_seconds:.2f}s")
    if max_memory_mb is not None:
        constraints.append(f"memory budget={max_memory_mb:.0f}MB")
    configured = ", ".join(constraints) or "configured safety budget"
    return (
        "No safe feature plan fits the "
        f"{configured}. Fast estimate: {fast.estimated_seconds:.2f}s, "
        f"{fast.estimated_peak_mb:.1f}MB peak, {fast.generated_features} generated features. "
        "Use a smaller discovery sample/input, lower max_features, increase the budget, "
        "or set effort='fast' after reviewing preview()."
    )
