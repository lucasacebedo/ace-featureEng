from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RiskDataset:
    key: str
    openml_id: int
    label: str
    positive_label: str | int | float | None = None
    target: str | None = None
    domain: str = "credit"


RISK_DATASETS: tuple[RiskDataset, ...] = (
    RiskDataset("german_credit", 31, "German Credit", positive_label="bad", target="class"),
    RiskDataset("credit_approval", 29, "Credit Approval", target="class"),
    RiskDataset("taiwan_default", 42477, "Default of Credit Card Clients", positive_label=1, target="y"),
    RiskDataset("give_me_some_credit", 43978, "Give Me Some Credit", positive_label=1, target="SeriousDlqin2yrs"),
    RiskDataset("credit_risk_dataset", 43454, "Credit Risk Dataset", positive_label=1, target="loan_status"),
    RiskDataset("home_credit_main", 45567, "Home Credit Default Risk - main table", positive_label=1, target="TARGET"),
    RiskDataset("heloc", 45026, "Home Equity Line of Credit", positive_label="Bad", target="RiskPerformance"),
    RiskDataset(
        "polish_bankruptcy_5y",
        42987,
        "Polish Companies Bankruptcy - 5 year",
        positive_label=1,
        target="class",
        domain="corporate_risk",
    ),
    RiskDataset("vehicle_loan_default", 46430, "Vehicle Loan Default Prediction", positive_label=1, target="loan_default"),
    RiskDataset(
        "german_credit_onehot",
        46421,
        "German Credit - expanded categorical representation",
        positive_label=0,
        target="creditability",
    ),
    RiskDataset(
        "bank_customer_churn",
        43390,
        "Bank Customer Churn",
        positive_label=1,
        target="Exited",
        domain="bank_risk_analytics",
    ),
    RiskDataset("australian_credit", 40509, "Australian Credit Approval", positive_label=-1, target="Y"),
    RiskDataset("credit_card_fraud", 42175, "Credit Card Fraud Detection", positive_label=1, target="Class", domain="fraud"),
    RiskDataset("fraud_detection_updated", 46359, "Fraud Detection Updated", positive_label=1, target="bad_flag", domain="fraud"),
    RiskDataset("baf_base", 46646, "Bank Account Fraud - base", positive_label=1, target="fraud_bool", domain="fraud"),
    RiskDataset("baf_variant_iii", 46796, "Bank Account Fraud - variant III", positive_label=1, target="fraud_bool", domain="fraud"),
    RiskDataset("baf_variant_iv", 46644, "Bank Account Fraud - variant IV", positive_label=1, target="fraud_bool", domain="fraud"),
)


DATASETS_BY_KEY = {dataset.key: dataset for dataset in RISK_DATASETS}
