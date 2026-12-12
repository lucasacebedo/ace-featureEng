from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

PlannerMode = Literal["deterministic", "hybrid"]

ALLOWED_FAMILIES = frozenset(
    {
        "amount_flag",
        "business_ratio",
        "business_window",
        "business_window_ratio",
        "controlled_cross",
        "deltas",
        "delinquency",
        "flags",
        "missingness",
        "ratios",
        "recency",
        "risk_composite",
        "shape",
        "temporal_series",
        "temporal_window",
    }
)


@dataclass(frozen=True)
class PlannerDirective:
    prioritize_families: tuple[str, ...] = ()
    deprioritize_families: tuple[str, ...] = ()
    deny_families: tuple[str, ...] = ()
    prioritize_series: tuple[str, ...] = ()
    deny_series: tuple[str, ...] = ()
    max_depth: int | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> PlannerDirective:
        def families(key: str) -> tuple[str, ...]:
            raw = value.get(key, ())
            if raw is None:
                return ()
            if not isinstance(raw, (list, tuple)):
                raise TypeError(f"{key} must be a list of registered family names")
            clean = tuple(str(x) for x in raw)
            unknown = sorted(set(clean) - ALLOWED_FAMILIES)
            if unknown:
                raise ValueError(f"Planner returned unsupported families: {unknown}")
            return clean

        def series(key: str) -> tuple[str, ...]:
            raw = value.get(key, ())
            if raw is None:
                return ()
            if not isinstance(raw, (list, tuple)):
                raise TypeError(f"{key} must be a list of temporal series names")
            return tuple(str(x) for x in raw)

        max_depth = value.get("max_depth")
        if max_depth is not None:
            max_depth = int(max_depth)
            if not 1 <= max_depth <= 4:
                raise ValueError("Agent max_depth must be between 1 and 4")
        return cls(
            prioritize_families=families("prioritize_families"),
            deprioritize_families=families("deprioritize_families"),
            deny_families=families("deny_families"),
            prioritize_series=series("prioritize_series"),
            deny_series=series("deny_series"),
            max_depth=max_depth,
        )


@dataclass(frozen=True)
class PlannerContext:
    task: str
    rows: int
    columns: int
    target_available: bool
    semantic_counts: Mapping[str, int]
    temporal_series: tuple[Mapping[str, Any], ...]
    available_families: tuple[str, ...]
    feature_budget: int
    max_depth: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "rows": self.rows,
            "columns": self.columns,
            "target_available": self.target_available,
            "semantic_counts": dict(self.semantic_counts),
            "temporal_series": [dict(x) for x in self.temporal_series],
            "available_families": list(self.available_families),
            "feature_budget": self.feature_budget,
            "max_depth": self.max_depth,
            "contract": {
                "return_only": [
                    "prioritize_families",
                    "deprioritize_families",
                    "deny_families",
                    "prioritize_series",
                    "deny_series",
                    "max_depth",
                ],
                "raw_data_is_not_provided": True,
                "code_execution_is_not_allowed": True,
            },
        }


PlannerCallback = Callable[[dict[str, Any]], Mapping[str, Any]]


def build_context(
    *,
    rows: int,
    roles: Iterable[str],
    temporal_groups: Iterable[Any],
    feature_budget: int,
    target_available: bool,
) -> PlannerContext:
    counts: dict[str, int] = {}
    roles_list = list(roles)
    for role in roles_list:
        counts[role] = counts.get(role, 0) + 1
    temporal = tuple(
        {
            "name": getattr(group, "name", "series"),
            "points": len(getattr(group, "inputs", ())),
            "periods": list(getattr(group, "periods", ())),
        }
        for group in temporal_groups
    )
    task = "supervised" if target_available else "unsupervised"
    return PlannerContext(
        task=task,
        rows=rows,
        columns=len(roles_list),
        target_available=target_available,
        semantic_counts=counts,
        temporal_series=temporal,
        available_families=tuple(sorted(ALLOWED_FAMILIES)),
        feature_budget=feature_budget,
        max_depth=4,
    )


def request_directive(
    mode: PlannerMode,
    context: PlannerContext,
    callback: PlannerCallback | None,
) -> PlannerDirective:
    if mode == "deterministic" or callback is None:
        return PlannerDirective()
    if mode != "hybrid":
        raise ValueError("planner must be 'deterministic' or 'hybrid'")
    response = callback(context.as_dict())
    if not isinstance(response, Mapping):
        raise TypeError("planner_callback must return a mapping, never executable code")
    directive = PlannerDirective.from_mapping(response)
    known_series = {str(item["name"]) for item in context.temporal_series}
    requested_series = set(directive.prioritize_series) | set(directive.deny_series)
    unknown = sorted(requested_series - known_series)
    if unknown:
        raise ValueError(f"Planner returned unknown temporal series: {unknown}")
    return directive


def apply_directive(
    specs: list[dict[str, Any]], directive: PlannerDirective
) -> list[dict[str, Any]]:
    prioritize = set(directive.prioritize_families)
    deprioritize = set(directive.deprioritize_families)
    deny = set(directive.deny_families)
    result: list[dict[str, Any]] = []
    for spec in specs:
        family = str(spec.get("family", ""))
        depth = int(spec.get("depth", 1))
        if family in deny:
            continue
        if directive.max_depth is not None and depth > directive.max_depth:
            continue
        item = dict(spec)
        priority = float(item.get("priority", 0.0))
        if family in prioritize:
            priority += 2.0
        if family in deprioritize:
            priority -= 2.0
        item["priority"] = priority
        result.append(item)
    result.sort(key=lambda x: float(x.get("priority", 0.0)), reverse=True)
    return result


def apply_series_directive(groups: list[Any], directive: PlannerDirective) -> list[Any]:
    if "temporal_series" in directive.deny_families:
        return []
    prioritize = set(directive.prioritize_series)
    deny = set(directive.deny_series)
    kept = [group for group in groups if getattr(group, "name", "") not in deny]
    return sorted(
        kept,
        key=lambda group: (
            getattr(group, "name", "") not in prioritize,
            getattr(group, "name", ""),
        ),
    )
