import numpy as np

from ace_feature_eng.temporal import (
    TEMPORAL_METRICS,
    TemporalGroup,
    detect_temporal_groups,
    plan_window_features,
    transform_temporal_reference,
)


def test_detects_monthly_series_oldest_to_newest():
    names = [f"balance_m{i}" for i in range(1, 7)] + ["age"]
    groups = detect_temporal_groups(names)
    assert len(groups) == 1
    assert groups[0].inputs == (5, 4, 3, 2, 1, 0)


def test_temporal_metrics_capture_direction_extremes_and_activity():
    matrix = np.array([
        [6, 5, 4, 3, 2, 1],
        [1, 2, 3, 4, 5, 6],
        [5, 5, 5, 5, 5, 5],
    ], dtype=float)
    group = detect_temporal_groups([f"balance_m{i}" for i in range(1, 7)])[0]
    out = transform_temporal_reference(matrix, [group])
    idx = {name: i for i, name in enumerate(TEMPORAL_METRICS)}
    assert out[0, idx["slope"]] > 0
    assert out[1, idx["slope"]] < 0
    assert out[0, idx["minimum"]] == 1.0
    assert out[0, idx["maximum"]] == 6.0
    assert out[0, idx["nonzero_count"]] == 6.0
    assert out[2, idx["current_to_mean_ratio"]] == 1.0
    assert out[0, idx["rsi"]] == 100.0
    assert abs(out[0, idx["acceleration"]]) < 1e-9
    assert out[0, idx["normalized_max_drawdown"]] == 0.0


def test_path_metrics_match_peak_drawdown_and_rsi():
    matrix = np.array([[10.0, 8.0, 6.0, 9.0, 3.0]], dtype=float)
    group = TemporalGroup("balance", tuple(range(5)), (5, 4, 3, 2, 1))
    out = transform_temporal_reference(matrix, [group])
    idx = {name: i for i, name in enumerate(TEMPORAL_METRICS)}
    assert abs(out[0, idx["acceleration"]] + 0.7) < 1e-9
    assert abs(out[0, idx["rsi"]] - (100.0 - (100.0 / (1.0 + 0.75 / 2.5)))) < 1e-9
    assert abs(out[0, idx["normalized_max_drawdown"]] - 0.7) < 1e-9


def test_plans_recent_vs_long_and_previous_windows():
    names = ["payment_l3m", "payment_l4-6m", "payment_l12m"]
    specs = plan_window_features(names)
    found = {spec["name"] for spec in specs}
    assert "payment_recent_long_ratio" in found
    assert "payment_recent_previous_ratio" in found
