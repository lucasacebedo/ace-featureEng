import pytest

from ace_feature_eng.planner import (
    PlannerDirective,
    apply_directive,
    build_context,
    request_directive,
)
from ace_feature_eng.temporal import TemporalGroup


def test_agent_receives_metadata_not_raw_data_and_can_only_reorder_registered_families():
    seen = {}

    def callback(context):
        seen.update(context)
        return {"prioritize_families": ["temporal_window"], "max_depth": 2}

    context = build_context(
        rows=1000,
        roles=["balance", "limit", "recency"],
        temporal_groups=[TemporalGroup("balance", (2, 1, 0, 3), (4, 3, 2, 1))],
        feature_budget=100,
        target_available=True,
    )
    directive = request_directive("hybrid", context, callback)
    assert "raw_data" not in seen
    assert seen["contract"]["raw_data_is_not_provided"] is True
    assert directive.max_depth == 2


def test_unknown_agent_family_is_rejected():
    with pytest.raises(ValueError):
        PlannerDirective.from_mapping({"prioritize_families": ["arbitrary_python"]})


def test_directive_reorders_without_inventing_new_features():
    specs = [
        {"name": "a", "family": "business_ratio", "priority": 5.0, "depth": 2},
        {"name": "b", "family": "temporal_window", "priority": 4.0, "depth": 2},
    ]
    out = apply_directive(specs, PlannerDirective(prioritize_families=("temporal_window",)))
    assert [x["name"] for x in out] == ["b", "a"]
    assert {x["name"] for x in out} == {"a", "b"}


def test_planner_can_prioritize_known_temporal_series_only():
    group = TemporalGroup("balance", (0, 1, 2, 3), (4, 3, 2, 1))
    context = build_context(
        rows=1000,
        roles=["balance"] * 4,
        temporal_groups=[group],
        feature_budget=64,
        target_available=True,
    )
    directive = request_directive(
        "hybrid",
        context,
        lambda _: {"prioritize_series": ["balance"]},
    )
    assert directive.prioritize_series == ("balance",)
    with pytest.raises(ValueError):
        request_directive(
            "hybrid",
            context,
            lambda _: {"prioritize_series": ["invented_series"]},
        )
