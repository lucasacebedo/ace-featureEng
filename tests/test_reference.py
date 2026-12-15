import numpy as np
import pandas as pd

from ace_feature_eng import AceFeatureEngineer, _reference
from ace_feature_eng._reference import (
    AutoConfig,
    _cross_cardinality,
    _encode_frame,
    _matrix_only,
    infer_role,
    plan_feature_specs,
)


def sample_frame(n=2000):
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "Current Balance": rng.gamma(2.0, 500.0, n),
            "Current Limit": rng.choice([500, 1000, 2500, 5000], n),
            "Payment Amount": rng.gamma(2.0, 100.0, n),
            "Payment Due Amount": rng.gamma(2.0, 80.0, n),
            "Current Arrears": rng.choice([0, 0, 0, 50, 100, 250], n),
            "Days Since Last Payment": rng.integers(0, 360, n),
            "Worst Status L6M": rng.integers(0, 6, n),
            "Region Segment": rng.choice(["north", "south", "east", "west"], n),
            "Address Confirmed Flag": rng.choice([False, True], n),
        }
    )


def test_semantic_roles():
    assert infer_role("Current Balance", 100, True) == "balance"
    assert infer_role("Current Limit", 10, True) == "limit"
    assert infer_role("Days Since Last Payment", 100, True) == "recency"
    assert infer_role("NBR Cash Advances", 20, True) == "count"
    assert infer_role("NUM Days Excess", 31, True) == "count"
    assert infer_role("NO Promises Made", 10, True) == "count"
    assert infer_role("Value Purchases", 1000, True) == "amount"
    assert infer_role("Value Balance Transfers", 1000, True) == "amount"
    assert infer_role("Customer Total Assets", 1000, True) == "amount"
    assert infer_role("credit_status", 10, True) == "status"
    assert infer_role("credit_score", 100, True) == "score"
    assert infer_role("current_credit_limit", 100, True) == "limit"
    assert infer_role("date_of_last_payment", 1000, True) == "date"
    assert infer_role("Months Since Account Opened", 100, True) == "tenure"
    assert infer_role("Number Payment Reversals L3M", 5, True) == "count"
    assert infer_role("Region Segment", 4, False) == "segment"
    assert infer_role("Date of Last Payment", 1000, True) == "date"
    assert infer_role("Date Account Opened", 1000, True) == "date"
    assert infer_role("Expected Loan Expiry Date", 1000, True) == "date"
    assert infer_role("Days Since Last Payment", 100, True) == "recency"


def test_default_plan_creates_risk_ratios_and_controlled_crosses():
    X = sample_frame()
    eng = AceFeatureEngineer(backend="python", keep_original=False).fit(X)
    names = set(eng.generated_feature_names_)
    assert "current_balance_over_current_limit" in names
    assert "payment_amount_over_current_balance" in names
    assert any("days_since_last_payment" in n and "region_segment" in n for n in names)
    assert len(names) <= eng.auto_config_.max_features


def test_transform_is_finite_or_nan_and_keeps_rows():
    X = sample_frame()
    X.loc[0, "Current Limit"] = 0
    out = AceFeatureEngineer(backend="python", keep_original=False).fit_transform(X)
    assert len(out) == len(X)
    assert out.shape[1] > 5
    ratio = out["current_balance_over_current_limit"].astype(float)
    assert np.isnan(ratio.iloc[0])


def test_cardinality_guard_rejects_explosive_cross():
    cfg = AutoConfig.resolve(100_000, 20)
    accepted, estimated, _ = _cross_cardinality(
        ["segment", "category", "recency"], [200, 200, 200], cfg
    )
    assert not accepted
    assert estimated > cfg.max_cardinality


def test_gpu_preference_never_requires_gpu():
    X = sample_frame(100)
    eng = AceFeatureEngineer(backend="gpu").fit(X)
    assert eng.backend_ in {"python", "rust"}


def test_default_grammar_does_not_invent_four_way_risk_composites():
    names = [
        "Current Balance",
        "Address Confirmed Flag",
        "Days Since Last Payment",
        "Region Segment",
    ]
    roles = ["balance", "flag", "recency", "segment"]
    uniques = [50000, 2, 365, 12]
    specs = plan_feature_specs(names, roles, uniques, rows=100_000)
    assert not any(s["family"] == "risk_composite" for s in specs)


def test_generic_numeric_names_do_not_generate_arbitrary_pairwise_features():
    names = [f"Attr{i}" for i in range(1, 65)]
    roles = ["numeric"] * len(names)
    uniques = [5000] * len(names)
    specs = plan_feature_specs(names, roles, uniques, rows=5910)
    families = {spec["family"] for spec in specs}
    assert specs
    assert not any(family.startswith("generic_") for family in families)
    assert all(len(spec["inputs"]) == 1 for spec in specs)
    assert len(specs) <= AutoConfig.resolve(5910, 64).max_features


def test_wide_numeric_planner_preserves_primary_transforms():
    names = [f"x{i}" for i in range(500)]
    roles = ["numeric"] * 500
    uniques = [256] * 500
    config = AutoConfig.resolve(12_000, 500)
    specs = plan_feature_specs(names, roles, uniques, rows=12_000)

    assert config.max_features >= 1_000
    assert sum(spec["operator"] == "signed_log1p" for spec in specs) == 500
    assert sum(spec["operator"] == "missing_flag" for spec in specs) == 500
    assert all(
        spec["operator"] == "signed_log1p"
        for spec in specs[:500]
    )


def test_matrix_only_matches_full_encoder_for_mixed_frame():
    frame = pd.DataFrame({
        "x": [1.0, 2.0, np.nan],
        "flag": pd.Series([True, False, None], dtype="boolean"),
        "segment": ["a", "b", None],
    })
    expected, _, _ = _encode_frame(frame)
    actual = _matrix_only(frame)
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_matrix_only_categorical_hashing_is_stable_and_c_contiguous():
    frame = pd.DataFrame(
        {
            "amount": [1.0, 2.0, 3.0, 4.0, 5.0],
            "segment": ["repeat", "repeat", "other", None, "repeat"],
        }
    )
    matrix = _matrix_only(frame)
    repeat_code = _encode_frame(pd.DataFrame({"segment": ["repeat"]}))[0][0, 0]
    other_code = _encode_frame(pd.DataFrame({"segment": ["other"]}))[0][0, 0]

    assert matrix.flags.c_contiguous
    assert matrix[0, 1] == repeat_code
    assert matrix[1, 1] == repeat_code
    assert matrix[2, 1] == other_code
    assert np.isnan(matrix[3, 1])
    assert matrix[4, 1] == repeat_code


def test_matrix_only_normalizes_homogeneous_numeric_dataframe_to_c_layout():
    base = np.arange(60.0, dtype=np.float64).reshape(12, 5)
    frame = pd.DataFrame(np.asfortranarray(base), columns=list("abcde"))
    matrix = _matrix_only(frame)
    assert matrix.flags.c_contiguous
    np.testing.assert_array_equal(matrix, base)


def test_categorical_only_tiny_table_never_returns_zero_features():
    rng = np.random.default_rng(77)
    n = 591
    X = pd.DataFrame(
        {
            f"cat_{j}": [f"value_{j}_{i}" for i in rng.integers(0, 250, size=n)]
            for j in range(6)
        }
    )
    eng = AceFeatureEngineer(
        backend="python",
        keep_original=False,
        quality_filter=False,
        random_state=77,
    )
    out = eng.fit_transform(X)

    assert eng.fallback_plan_used_
    assert out.shape[0] == n
    assert out.shape[1] == 6
    assert all(name.endswith("_identity") for name in out.columns)


def test_fallback_identity_is_not_used_when_normal_grammar_has_candidates():
    X = sample_frame(300)
    eng = AceFeatureEngineer(
        backend="python",
        keep_original=False,
        quality_filter=False,
    ).fit(X)
    assert not eng.fallback_plan_used_


def test_identity_fallback_preserves_fractional_categories(monkeypatch):
    rng = np.random.default_rng(91)
    n = 591
    values = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5], dtype=float)
    X = pd.DataFrame(
        {
            f"x{j}": rng.choice(values + j * 0.01, size=n)
            for j in range(6)
        }
    )
    eng = AceFeatureEngineer(
        backend="python",
        keep_original=False,
        quality_filter=False,
        random_state=91,
    )

    def force_identity_fallback(frame, y):
        del y
        specs = eng._fallback_identity_specs([str(c) for c in frame.columns])
        eng.fallback_plan_used_ = True
        eng.planner_context_ = {}
        eng.planner_directive_ = None
        return specs, []

    monkeypatch.setattr(eng, "_candidate_plan", force_identity_fallback)
    out = eng.fit_transform(X)

    assert eng.fallback_plan_used_
    assert out.shape[1] == X.shape[1]
    assert all(isinstance(out[col].dtype, pd.CategoricalDtype) for col in out.columns)
    observed = out["x0_identity"].astype(float).to_numpy()
    np.testing.assert_allclose(observed, X["x0"].to_numpy())



def test_matrix_only_object_hash_matches_string_reference():
    frame = pd.DataFrame(
        {
            "cat": pd.Series(["a", "b", None, "a"], dtype="object"),
            "mixed": pd.Series([1, "1", None, 2], dtype="object"),
        }
    )
    actual = _reference._matrix_only(frame)

    expected = np.empty_like(actual)
    for j, name in enumerate(frame.columns):
        values = frame[name].astype("string")
        codes, uniques = pd.factorize(
            values,
            sort=False,
            use_na_sentinel=True,
        )
        expected[codes < 0, j] = np.nan
        present = codes >= 0
        if np.any(present):
            hashed = np.fromiter(
                (_reference._stable_string_code(str(value)) for value in uniques),
                dtype=np.float64,
                count=len(uniques),
            )
            expected[present, j] = hashed[codes[present]]

    np.testing.assert_allclose(actual, expected, equal_nan=True)
