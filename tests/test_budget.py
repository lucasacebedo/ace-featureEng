import pytest

from ace_feature_eng.budget import (
    ComputationBudgetExceeded,
    PlanEstimate,
    choose_effort,
)


def e(name, seconds):
    return PlanEstimate(name, 10, 0, seconds, 100, 200, 100, 0.01)


def test_auto_selects_highest_quality_within_budget():
    selected, _ = choose_effort([e("fast", 1), e("balanced", 5), e("full", 20)], "auto", 6)
    assert selected == "balanced"


def test_auto_refuses_to_launch_when_even_fast_exceeds_budget():
    with pytest.raises(ComputationBudgetExceeded):
        choose_effort([e("fast", 10), e("balanced", 20), e("full", 30)], "auto", 5)


def test_explicit_effort_is_respected():
    selected, _ = choose_effort([e("fast", 10), e("balanced", 20), e("full", 30)], "full", 5)
    assert selected == "full"
