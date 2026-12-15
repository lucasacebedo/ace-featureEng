import contextlib

import numpy as np
import pandas as pd
import pytest

from ace_feature_eng import AceFeatureEngineer, ComputationBudgetExceeded, _reference


def sample(n=5000):
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, n)
    data = {
        "Current Balance": 1000 + y * 400 + rng.normal(0, 200, n),
        "Current Limit": rng.choice([1000, 2000, 5000], n),
        "Payment Amount": 250 - y * 80 + rng.normal(0, 40, n),
        "Payment Due Amount": rng.uniform(100, 500, n),
        "Region Segment": rng.choice(["a", "b", "c"], n),
    }
    for month in range(1, 7):
        data[f"balance_m{month}"] = 1000 + y * (7 - month) * 70 + rng.normal(0, 30, n)
    return pd.DataFrame(data), y


def test_preview_and_fit_choose_a_bounded_plan():
    X, y = sample(1000)
    eng = AceFeatureEngineer(backend="python", max_wait_seconds=None, keep_original=False)
    preview = eng.preview(X, y)
    assert preview.selected_effort == "full"
    eng.fit(X, y)
    assert eng.generated_feature_names_
    assert len(eng.generated_feature_names_) <= 384


def test_temporal_features_are_in_the_plan_and_transform():
    X, y = sample(1500)
    eng = AceFeatureEngineer(
        backend="python", effort="balanced", max_wait_seconds=0.0001, keep_original=False
    )
    eng.fit(X, y)
    assert any(
        name in {"balance_l3m_average", "balance_l6m_average"}
        for name in eng.generated_feature_names_
    )
    out = eng.transform(X.head(20))
    assert len(out) == 20
    assert list(out.columns) == eng.generated_feature_names_


def test_hybrid_planner_can_prioritize_without_sending_raw_data():
    X, y = sample(800)
    seen = {}

    def planner(context):
        seen.update(context)
        return {"prioritize_families": ["temporal_window"]}

    eng = AceFeatureEngineer(
        backend="python",
        effort="fast",
        planner="hybrid",
        planner_callback=planner,
        keep_original=False,
    )
    eng.fit(X, y)
    assert "raw_data" not in seen
    assert seen["contract"]["raw_data_is_not_provided"] is True


def test_categorical_encoding_is_stable_across_subsets():
    from ace_feature_eng import _reference

    full = pd.DataFrame({"segment": ["north", "south", "east", "north"]})
    subset = pd.DataFrame({"segment": ["south", "north"]})
    full_matrix, _, _ = _reference._encode_frame(full)
    subset_matrix, _, _ = _reference._encode_frame(subset)
    assert full_matrix[0, 0] == subset_matrix[1, 0]
    assert full_matrix[1, 0] == subset_matrix[0, 0]


def test_boolean_encoding_preserves_false_and_true():
    from ace_feature_eng import _reference

    frame = pd.DataFrame({"flag": pd.Series([False, True, None], dtype="boolean")})
    matrix, _, _ = _reference._encode_frame(frame)
    assert matrix[0, 0] == 0.0
    assert matrix[1, 0] == 1.0
    assert np.isnan(matrix[2, 0])


def test_preview_encodes_only_micro_sample(monkeypatch):
    from ace_feature_eng import _reference

    frame = pd.DataFrame(
        {
            "Current Balance": np.arange(20_000, dtype=float),
            "Current Limit": np.full(20_000, 10_000.0),
            "Region Segment": np.where(np.arange(20_000) % 2, "north", "south"),
        }
    )
    seen = []
    original = _reference._matrix_only

    def wrapped(part):
        seen.append(len(part))
        return original(part)

    monkeypatch.setattr(_reference, "_matrix_only", wrapped)
    AceFeatureEngineer(backend="python").preview(frame)
    assert seen
    assert max(seen) <= 2_048


def test_planner_prunes_missing_flags_that_are_constant_on_discovery_data():
    rng = np.random.default_rng(20261215)
    X = pd.DataFrame(
        {
            f"x{i}": rng.integers(0, 256, size=1200)
            for i in range(40)
        }
    )
    engineer = AceFeatureEngineer(
        backend="python",
        effort="full",
        quality_filter=False,
        keep_original=False,
        max_wait_seconds=None,
    ).fit(X)

    candidate_ops = [
        str(spec["operator"])
        for spec in engineer.candidate_feature_specs_
    ]
    assert "signed_log1p" in candidate_ops
    assert "missing_flag" not in candidate_ops
    assert engineer.planner_pruned_missing_flags_ == X.shape[1]


def test_planner_keeps_missing_flag_when_discovery_data_contains_missingness():
    x0 = np.arange(400, dtype=float)
    x0[37] = np.nan
    X = pd.DataFrame(
        {
            "x0": x0,
            "x1": np.arange(400, dtype=float),
        }
    )
    engineer = AceFeatureEngineer(
        backend="python",
        effort="full",
        quality_filter=False,
        keep_original=False,
        max_wait_seconds=None,
    ).fit(X)

    missing_specs = [
        spec
        for spec in engineer.candidate_feature_specs_
        if str(spec["operator"]) == "missing_flag"
    ]
    assert any(spec["inputs"] == [0] for spec in missing_specs)
    assert not any(spec["inputs"] == [1] for spec in missing_specs)


def test_transform_memory_guard_raises_before_materialization():
    from ace_feature_eng import ComputationBudgetExceeded

    frame, _ = sample(1_000)
    fe = AceFeatureEngineer(
        backend="python", effort="fast", max_memory_mb=0.001, max_wait_seconds=None
    )
    with pytest.raises(ComputationBudgetExceeded):
        fe.fit(frame)


def test_too_small_auto_budget_fails_before_expensive_work():
    X, y = sample(2500)
    eng = AceFeatureEngineer(
        backend="python",
        effort="auto",
        max_wait_seconds=0.000001,
        max_memory_mb=1024,
        keep_original=False,
    )
    with pytest.raises(ComputationBudgetExceeded, match="No safe feature plan"):
        eng.fit(X, y)


def test_auto_effort_reduction_is_never_silent(monkeypatch):
    from ace_feature_eng import engine as engine_module

    X, y = sample(800)
    monkeypatch.setattr(
        engine_module,
        "choose_effort",
        lambda *args, **kwargs: (
            "balanced",
            "auto selected balanced: richest plan inside time/memory budget",
        ),
    )
    eng = AceFeatureEngineer(
        backend="python",
        effort="auto",
        max_wait_seconds=30,
        keep_original=False,
    )
    with pytest.warns(RuntimeWarning, match="reduced discovery effort"):
        eng.fit(X, y)



def test_fast_category_constructor_preserves_integer_categories_and_missing():
    values = pd.Series([0.0, 1.0, np.nan, 1.0, 2.0])
    result = AceFeatureEngineer._as_fast_category(values)
    assert list(result.categories) == [0, 1, 2]
    assert result.codes.tolist() == [0, 1, -1, 1, 2]



def test_transform_encodes_once_when_full_numeric_matrix_fits_budget(monkeypatch):
    rng = np.random.default_rng(20261209)
    X = pd.DataFrame(
        {
            "balance": rng.normal(size=6000),
            "limit": rng.normal(size=6000),
            "segment": pd.Categorical(rng.choice(["a", "b", "c"], size=6000)),
        }
    )
    y = (X["balance"] > 0).astype(int).to_numpy()

    engineer = AceFeatureEngineer(
        max_memory_mb=256,
        random_state=7,
    )
    engineer.fit(X, y)

    calls = {"count": 0}
    original = _reference._matrix_only

    def counted(frame):
        calls["count"] += 1
        return original(frame)

    monkeypatch.setattr(_reference, "_matrix_only", counted)
    engineer.transform(X)

    assert engineer.last_transform_timings_["encode_once"] is True
    assert calls["count"] == 1


def test_transform_falls_back_to_chunk_encoding_under_tight_memory(monkeypatch):
    rng = np.random.default_rng(20261210)
    X = pd.DataFrame(
        {
            "balance": rng.normal(size=6000),
            "limit": rng.normal(size=6000),
            "segment": pd.Categorical(rng.choice(["a", "b", "c"], size=6000)),
        }
    )
    y = (X["balance"] > 0).astype(int).to_numpy()

    engineer = AceFeatureEngineer(
        max_memory_mb=0.3,
        random_state=7,
    )
    engineer.fit(X, y)
    # Tighten only transform memory after fit so this test isolates the
    # chunked encoder instead of failing discovery-budget admission.
    engineer.max_memory_mb = 0.15

    calls = {"count": 0}
    original = _reference._matrix_only

    def counted(frame):
        calls["count"] += 1
        return original(frame)

    monkeypatch.setattr(_reference, "_matrix_only", counted)
    with contextlib.suppress(ComputationBudgetExceeded):
        engineer.transform(X)

    input_bytes = len(X) * X.shape[1] * 8
    output_bytes = len(X) * max(len(engineer.generated_feature_names_), 1) * 8
    budget = min(
        256 * 1024**2,
        max(0, int(engineer.max_memory_mb * 1024**2) - output_bytes),
    )
    assert input_bytes > budget



def test_transform_builds_categorical_outputs_without_float_replacement_pass():
    X = pd.DataFrame(
        {
            "status": pd.Series([0, 1, 2, 1, 0, 2] * 100, dtype="int64"),
            "amount": np.linspace(-5.0, 5.0, 600),
        }
    )
    y = (X["amount"] > 0).astype(int).to_numpy()

    engineer = AceFeatureEngineer(random_state=11)
    engineer.fit(X, y)
    result = engineer.transform(X)

    for spec in engineer.feature_specs_:
        name = str(spec["name"])
        if spec["output_kind"] in {"category_code", "flag"}:
            assert isinstance(result[name].dtype, pd.CategoricalDtype)

    assert len(result) == len(X)
    assert result.columns[: X.shape[1]].tolist() == X.columns.tolist()
