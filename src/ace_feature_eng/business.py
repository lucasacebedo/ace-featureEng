from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class BusinessConcept:
    concept: str
    confidence: float
    reason: str


@dataclass(frozen=True)
class BusinessRelationRule:
    numerator: str
    denominator: str
    label: str
    priority: float


_RELATIONS: tuple[BusinessRelationRule, ...] = (
    BusinessRelationRule("current_balance", "credit_limit", "utilisation", 13.0),
    BusinessRelationRule("payment", "statement_balance", "payment_to_statement_balance", 12.8),
    BusinessRelationRule("payment", "current_balance", "payment_to_balance", 12.5),
    BusinessRelationRule("payment", "payment_due", "payment_coverage", 13.0),
    BusinessRelationRule("arrears", "current_balance", "arrears_to_balance", 12.5),
    BusinessRelationRule("current_balance", "original_amount", "balance_remaining", 12.0),
    BusinessRelationRule(
        "outstanding_principal",
        "original_amount",
        "principal_remaining",
        12.5,
    ),
    BusinessRelationRule("current_balance", "asset_value", "loan_to_value", 13.0),
    BusinessRelationRule("debit", "credit", "debits_to_credits", 11.8),
    BusinessRelationRule("cash_advance", "credit_limit", "cash_advance_to_limit", 11.5),
    BusinessRelationRule("cash_advance", "debit", "cash_advance_share_of_debits", 11.0),
)


def _normalize(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _has(text: str, *phrases: str) -> bool:
    return any(phrase in text for phrase in phrases)


def infer_business_concept(name: str, semantic_role: str) -> BusinessConcept:
    """Infer a narrow economic concept from a name and a coarse semantic role.

    The classifier is intentionally conservative: it recognizes only concepts
    that support defensible reusable relationships. Unknown columns remain
    unknown rather than being combined arbitrarily.
    """

    n = _normalize(name)
    role = str(semantic_role)

    if _has(
        n,
        "statement balance",
        "billing balance",
        "balance at statement",
        "saldo extracto",
        "saldo de extracto",
    ):
        return BusinessConcept("statement_balance", 1.0, "statement-balance phrase")

    if (
        _has(n, "original", "initial", "opening")
        and _has(n, "loan", "borrow", "principal", "balance", "amount", "monto", "saldo")
    ):
        return BusinessConcept("original_amount", 1.0, "original/initial amount phrase")

    if _has(
        n,
        "outstanding principal",
        "principal outstanding",
        "current principal",
        "remaining principal",
        "principal pendiente",
        "capital pendiente",
    ):
        return BusinessConcept(
            "outstanding_principal",
            1.0,
            "outstanding-principal phrase",
        )

    if _has(
        n,
        "asset value",
        "collateral value",
        "property value",
        "vehicle value",
        "security value",
        "valor activo",
        "valor garantia",
        "valor inmueble",
    ):
        return BusinessConcept("asset_value", 1.0, "asset/collateral value phrase")

    if _has(
        n,
        "cash advance",
        "cash withdrawal",
        "adelanto efectivo",
        "anticipo efectivo",
    ):
        return BusinessConcept("cash_advance", 1.0, "cash-advance phrase")

    if _has(
        n,
        "payment due",
        "amount due",
        "minimum payment",
        "instalment due",
        "installment due",
        "cuota debida",
        "pago debido",
    ):
        return BusinessConcept("payment_due", 1.0, "payment-due phrase")

    if _has(n, "arrears", "past due", "overdue", "mora", "vencido"):
        return BusinessConcept("arrears", 1.0, "arrears/past-due phrase")

    if _has(
        n,
        "credit limit",
        "current limit",
        "facility limit",
        "limite credito",
        "limite actual",
    ):
        return BusinessConcept("credit_limit", 1.0, "credit-limit phrase")

    if _has(
        n,
        "total debit",
        "customer debit",
        "debit turnover",
        "debits posted",
        "debitos",
        "debito total",
    ):
        return BusinessConcept("debit", 1.0, "debit-flow phrase")

    if _has(
        n,
        "total credit",
        "customer credit",
        "credit turnover",
        "credits posted",
        "creditos",
        "credito total",
    ):
        return BusinessConcept("credit", 1.0, "credit-flow phrase")

    if _has(
        n,
        "payment",
        "repayment",
        "payments posted",
        "paid amount",
        "pago",
        "pagos",
    ):
        return BusinessConcept("payment", 0.95, "payment phrase")

    if _has(
        n,
        "current balance",
        "account balance",
        "saldo actual",
        "saldo corriente",
    ):
        return BusinessConcept("current_balance", 1.0, "current-balance phrase")

    if role == "limit":
        return BusinessConcept("credit_limit", 0.78, "semantic limit role")
    if role == "payment_due":
        return BusinessConcept("payment_due", 0.80, "semantic payment-due role")
    if role == "payment":
        return BusinessConcept("payment", 0.76, "semantic payment role")
    if role == "arrears":
        return BusinessConcept("arrears", 0.80, "semantic arrears role")
    if role == "balance":
        return BusinessConcept("current_balance", 0.72, "semantic balance role")
    if role == "amount":
        return BusinessConcept("amount", 0.55, "generic amount role")
    if role == "count":
        return BusinessConcept("count", 0.70, "semantic count role")
    if role == "status":
        return BusinessConcept("status", 0.80, "semantic status role")
    if role == "recency":
        return BusinessConcept("recency", 0.80, "semantic recency role")
    if role == "tenure":
        return BusinessConcept("tenure", 0.80, "semantic tenure role")
    if role == "date":
        return BusinessConcept("date", 0.70, "semantic date role")
    return BusinessConcept("unknown", 0.0, "no supported business concept")


_TEMPORAL_SIGNATURES = (
    re.compile(r"(?:^| )(?:m|month) ?(\d{1,2})(?:$| )", re.I),
    re.compile(r"(?:^| )l(\d{1,2})m(?:$| )", re.I),
    re.compile(r"(?:^| )(\d{1,2})m ago(?:$| )", re.I),
)


def temporal_signature(name: str) -> str | None:
    n = _normalize(name)
    for pattern in _TEMPORAL_SIGNATURES:
        match = pattern.search(n)
        if match:
            return f"m{int(match.group(1))}"
    window = re.search(
        r"(?:^| )l(\d{1,2}) ?(?:to|-)? ?(\d{1,2})?m(?:$| )",
        n,
    )
    if window:
        start = int(window.group(1))
        end = int(window.group(2) or start)
        return f"l{start}_{end}"
    return None


def _compatible_period(left_name: str, right_name: str) -> bool:
    left = temporal_signature(left_name)
    right = temporal_signature(right_name)
    if left is None and right is None:
        return True
    return left is not None and left == right


def _clean(name: str) -> str:
    return "_".join(_normalize(name).split())


def plan_business_features(
    names: list[str],
    roles: list[str],
    unique_counts: list[int],
    rows: int,
    *,
    max_features: int | None = None,
) -> list[dict[str, object]]:
    """Plan a sparse set of economically meaningful relationships.

    Complexity is bounded by the small relation registry, not by every numeric
    pair in the dataset. Columns are grouped by recognized concepts and only
    concept pairs with a defensible business interpretation are considered.
    """

    if not names:
        return []

    matches = [
        infer_business_concept(name, role)
        for name, role in zip(names, roles, strict=True)
    ]
    by_concept: dict[str, list[int]] = {}
    for index, match in enumerate(matches):
        if match.concept != "unknown":
            by_concept.setdefault(match.concept, []).append(index)

    cap = max_features
    if cap is None:
        cap = min(64, max(12, 4 * math.ceil(math.sqrt(max(len(names), 1)))))

    specs: list[dict[str, object]] = []
    seen: set[str] = set()

    for rule in _RELATIONS:
        numerators = by_concept.get(rule.numerator, ())
        denominators = by_concept.get(rule.denominator, ())
        if not numerators or not denominators:
            continue

        relation_candidates: list[tuple[float, int, int]] = []
        for numerator in numerators:
            for denominator in denominators:
                if numerator == denominator:
                    continue
                if not _compatible_period(names[numerator], names[denominator]):
                    continue
                confidence = (
                    matches[numerator].confidence
                    + matches[denominator].confidence
                ) / 2.0
                relation_candidates.append(
                    (rule.priority + confidence, numerator, denominator)
                )

        relation_candidates.sort(reverse=True)
        for score, numerator, denominator in relation_candidates[:8]:
            name = f"{_clean(names[numerator])}_over_{_clean(names[denominator])}"
            if name in seen:
                continue
            seen.add(name)
            specs.append(
                {
                    "name": name,
                    "family": "business_ratio",
                    "operator": "safe_ratio",
                    "inputs": [numerator, denominator],
                    "depth": 2,
                    "estimated_cardinality": min(
                        int(unique_counts[numerator]),
                        int(unique_counts[denominator]),
                        max(int(rows), 1),
                    ),
                    "output_kind": "numeric",
                    "priority": float(score),
                    "business_relation": rule.label,
                    "business_confidence": float(
                        (
                            matches[numerator].confidence
                            + matches[denominator].confidence
                        )
                        / 2.0
                    ),
                }
            )

    specs.sort(key=lambda item: float(item["priority"]), reverse=True)
    return specs[: int(cap)]


def business_semantic_summary(
    names: Iterable[str],
    roles: Iterable[str],
) -> dict[str, object]:
    pairs = list(zip(names, roles, strict=True))
    concepts = [
        (str(name), infer_business_concept(str(name), str(role)))
        for name, role in pairs
    ]
    recognized = [
        (name, match)
        for name, match in concepts
        if match.concept != "unknown"
    ]
    concept_counts: dict[str, int] = {}
    for _, match in recognized:
        concept_counts[match.concept] = concept_counts.get(match.concept, 0) + 1
    return {
        "columns": len(concepts),
        "recognized_columns": len(recognized),
        "coverage": float(len(recognized) / max(len(concepts), 1)),
        "concept_counts": concept_counts,
        "columns_by_concept": {
            name: match.concept
            for name, match in concepts
            if match.concept != "unknown"
        },
    }
