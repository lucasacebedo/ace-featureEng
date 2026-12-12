import pandas as pd

from ace_feature_eng import AceFeatureEngineer
from ace_feature_eng.business import (
    business_semantic_summary,
    infer_business_concept,
    plan_business_features,
    plan_business_window_features,
)


def test_business_concepts_recognize_credit_relationship_inputs():
    assert infer_business_concept("Current Balance", "balance").concept == "current_balance"
    assert infer_business_concept("Current Credit Limit", "limit").concept == "credit_limit"
    assert infer_business_concept("Outstanding Principal", "balance").concept == "outstanding_principal"
    assert infer_business_concept("Original Loan Amount", "amount").concept == "original_amount"
    assert infer_business_concept("Current Asset Value", "numeric").concept == "current_asset_value"
    assert infer_business_concept("Original Asset Value", "numeric").concept == "original_asset_value"


def test_business_planner_emits_canonical_ratios_only():
    names = [
        "Current Balance",
        "Current Credit Limit",
        "Payment Amount",
        "Payment Due Amount",
        "Current Asset Value",
        "Original Loan Amount",
        "Outstanding Principal",
        "Total Customer Debits",
        "Total Customer Credits",
        "Cash Advance Amount",
    ]
    roles = [
        "balance",
        "limit",
        "payment",
        "payment_due",
        "numeric",
        "amount",
        "balance",
        "amount",
        "amount",
        "amount",
    ]
    specs = plan_business_features(
        names,
        roles,
        [1000] * len(names),
        rows=10000,
    )
    by_name = {spec["name"]: spec for spec in specs}

    assert "current_balance_over_current_credit_limit" in by_name
    assert "payment_amount_over_current_balance" in by_name
    assert "payment_amount_over_payment_due_amount" in by_name
    assert "current_balance_over_current_asset_value" in by_name
    assert "outstanding_principal_over_original_loan_amount" in by_name
    assert "total_customer_debits_over_total_customer_credits" in by_name
    assert "cash_advance_amount_over_current_credit_limit" in by_name

    # Reciprocal duplicates are intentionally absent.
    assert "current_credit_limit_over_current_balance" not in by_name
    assert "current_asset_value_over_current_balance" not in by_name


def test_temporal_affinity_prevents_cross_lag_explosion():
    names = [
        "balance_m1",
        "balance_m2",
        "limit_m1",
        "limit_m2",
    ]
    roles = ["balance", "balance", "limit", "limit"]
    specs = plan_business_features(names, roles, [100] * 4, rows=1000)
    names_out = {spec["name"] for spec in specs}
    assert "balance_m1_over_limit_m1" in names_out
    # Direct month-level ratios are limited to the current period. Multi-month
    # behavior is represented by the fused L3M/L6M/L12M window planner.
    assert "balance_m2_over_limit_m2" not in names_out
    assert "balance_m1_over_limit_m2" not in names_out
    assert "balance_m2_over_limit_m1" not in names_out


def test_engine_exposes_business_semantic_diagnostics():
    frame = pd.DataFrame(
        {
            "Current Balance": [100.0, 200.0, 300.0, 400.0],
            "Current Credit Limit": [500.0, 500.0, 600.0, 800.0],
            "Unmapped Metric": [1.0, 3.0, 2.0, 5.0],
        }
    )
    engineer = AceFeatureEngineer(
        backend="python",
        keep_original=False,
        quality_filter=False,
    ).fit(frame)

    summary = engineer.business_semantics_
    assert summary["recognized_columns"] >= 2
    assert summary["coverage"] >= 2 / 3
    assert summary["planned_business_features"] >= 1
    assert "current_balance_over_current_credit_limit" in engineer.generated_feature_names_


def test_summary_is_conservative_for_anonymous_columns():
    summary = business_semantic_summary(
        ["Attr1", "Attr2", "Attr3"],
        ["numeric", "numeric", "numeric"],
    )
    assert summary["recognized_columns"] == 0
    assert summary["coverage"] == 0.0


def test_business_window_planner_creates_catalog_style_windows():
    names = (
        [f"current_balance_m{i}" for i in range(1, 13)]
        + [f"current_limit_m{i}" for i in range(1, 13)]
        + [f"delinquency_status_m{i}" for i in range(1, 13)]
        + [f"payment_m{i}" for i in range(1, 7)]
        + [f"payment_due_m{i}" for i in range(1, 7)]
    )
    roles = (
        ["balance"] * 12
        + ["limit"] * 12
        + ["status"] * 12
        + ["payment"] * 6
        + ["payment_due"] * 6
    )
    specs, covered = plan_business_window_features(
        names,
        roles,
        [1000] * len(names),
        rows=10000,
    )
    by_name = {spec["name"]: spec for spec in specs}

    assert "current_balance_l3m_average" in by_name
    assert "current_balance_l6m_average" in by_name
    assert "current_limit_l12m_maximum" in by_name
    assert "current_limit_l12m_minimum" in by_name
    assert "current_balance_over_current_limit_l3m" in by_name
    assert "current_balance_current_over_l3m_average" in by_name
    assert "current_balance_current_over_l6m_average" in by_name
    assert by_name["current_balance_over_current_limit_l3m"]["operator"] == "sum_ratio"

    assert "delinquency_status_l3m_worst" in by_name
    assert "delinquency_status_l3m_count_ge_1" in by_name
    assert "delinquency_status_l6m_count_ge_2" in by_name
    assert "delinquency_status_l6m_count_ge_3" in by_name

    assert "payment_l3m_average" in by_name
    assert "payment_over_payment_due_l6m" in by_name
    assert {
        "current_balance",
        "current_limit",
        "delinquency_status",
        "payment",
        "payment_due",
    } <= covered


def test_business_window_planner_skips_anonymous_numeric_monthly_series():
    names = [f"attr_m{i}" for i in range(1, 13)]
    specs, covered = plan_business_window_features(
        names,
        ["numeric"] * len(names),
        [1000] * len(names),
        rows=10000,
    )
    assert specs == []
    assert covered == set()


def test_first_payment_default_is_planned_only_with_required_business_inputs():
    names = ["Current Delinquency Status", "Months Since Account Opened", "Noise"]
    roles = ["status", "tenure", "numeric"]
    specs = plan_business_features(names, roles, [10, 120, 1000], rows=5000)
    events = [spec for spec in specs if spec["family"] == "business_event"]
    assert len(events) == 1
    assert events[0]["operator"] == "first_payment_default"
    assert events[0]["business_relation"] == "first_payment_default"
