from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass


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
    BusinessRelationRule("current_balance", "current_asset_value", "loan_to_value", 13.2),
    BusinessRelationRule("current_balance", "asset_value", "loan_to_value", 13.0),
    BusinessRelationRule("original_amount", "original_asset_value", "original_loan_to_value", 13.2),
    BusinessRelationRule("original_amount", "asset_value", "original_loan_to_value", 13.0),
    BusinessRelationRule("maximum_balance", "credit_limit", "highest_utilisation", 12.2),
    BusinessRelationRule("minimum_balance", "credit_limit", "lowest_utilisation", 12.2),
    BusinessRelationRule("debit", "credit", "debits_to_credits", 11.8),
    BusinessRelationRule("cash_advance", "credit_limit", "cash_advance_to_limit", 11.5),
    BusinessRelationRule("cash_advance", "debit", "cash_advance_share_of_debits", 11.0),
    BusinessRelationRule("broken_promise", "promise_made", "broken_promise_rate", 12.0),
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

    if (
        _has(n, "original asset", "initial asset", "original collateral", "valor activo original")
    ):
        return BusinessConcept(
            "original_asset_value",
            1.0,
            "original asset/collateral value phrase",
        )

    if (
        _has(n, "current asset", "current collateral", "current property", "valor activo actual")
    ):
        return BusinessConcept(
            "current_asset_value",
            1.0,
            "current asset/collateral value phrase",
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
        return BusinessConcept("asset_value", 0.9, "generic asset/collateral value phrase")

    if _has(
        n,
        "cash advance",
        "cash withdrawal",
        "adelanto efectivo",
        "anticipo efectivo",
    ):
        return BusinessConcept("cash_advance", 1.0, "cash-advance phrase")

    if _has(n, "broken promise", "broken promises", "promesa rota", "promesas rotas"):
        return BusinessConcept("broken_promise", 1.0, "broken-promise phrase")

    if _has(n, "promises made", "promise made", "promesas realizadas", "promesas hechas"):
        return BusinessConcept("promise_made", 1.0, "promise-made phrase")

    if _has(
        n,
        "customer total assets",
        "customer assets",
        "total assets",
        "activos totales",
        "activos cliente",
    ):
        return BusinessConcept("customer_assets", 0.95, "customer-assets phrase")

    if _has(n, "minimum balance", "min balance", "saldo minimo"):
        return BusinessConcept("minimum_balance", 1.0, "minimum-balance phrase")

    if _has(n, "maximum balance", "max balance", "saldo maximo"):
        return BusinessConcept("maximum_balance", 1.0, "maximum-balance phrase")

    if _has(
        n,
        "delinquency status",
        "missed payments",
        "missed payment",
        "estado mora",
        "pagos incumplidos",
    ):
        return BusinessConcept("delinquency_status", 1.0, "delinquency-status phrase")

    if _has(n, "account status", "customer status", "client status", "estado cuenta", "estado cliente"):
        return BusinessConcept("account_status", 0.95, "ordinal status phrase")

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
    if _has(
        n,
        "months since account opened",
        "months since opened",
        "account age months",
        "months on book",
        "meses desde apertura",
    ):
        return BusinessConcept("account_tenure", 1.0, "account-tenure phrase")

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


def _relation_roles_compatible(
    label: str,
    numerator_role: str,
    denominator_role: str,
) -> bool:
    amount_like = {
        "amount",
        "balance",
        "limit",
        "payment",
        "payment_due",
        "arrears",
        "rate",
        "numeric",
    }
    if label == "broken_promise_rate":
        return numerator_role == "count" and denominator_role == "count"
    if label == "debits_to_credits":
        return numerator_role == denominator_role and numerator_role in {
            "count",
            "amount",
            "numeric",
        }
    if label in {
        "utilisation",
        "payment_to_statement_balance",
        "payment_to_balance",
        "payment_coverage",
        "arrears_to_balance",
        "balance_remaining",
        "principal_remaining",
        "loan_to_value",
        "original_loan_to_value",
        "highest_utilisation",
        "lowest_utilisation",
        "cash_advance_to_limit",
        "cash_advance_share_of_debits",
    }:
        return numerator_role in amount_like and denominator_role in amount_like
    return True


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
                if not _relation_roles_compatible(
                    rule.label,
                    str(roles[numerator]),
                    str(roles[denominator]),
                ):
                    continue
                if not _compatible_period(names[numerator], names[denominator]):
                    continue
                numerator_period = temporal_signature(names[numerator])
                denominator_period = temporal_signature(names[denominator])
                if (
                    numerator_period is not None
                    or denominator_period is not None
                ) and (
                    numerator_period != "m1"
                    or denominator_period != "m1"
                ):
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

    delinquency = by_concept.get("delinquency_status", ())
    account_tenure = by_concept.get("account_tenure", ())
    if delinquency and account_tenure:
        for status_index in delinquency[:2]:
            for tenure_index in account_tenure[:2]:
                name = (
                    f"{_clean(names[status_index])}_x_"
                    f"{_clean(names[tenure_index])}_first_payment_default"
                )
                if name in seen:
                    continue
                seen.add(name)
                specs.append(
                    {
                        "name": name,
                        "family": "business_event",
                        "operator": "first_payment_default",
                        "inputs": [status_index, tenure_index],
                        "depth": 2,
                        "estimated_cardinality": 2,
                        "output_kind": "flag",
                        "priority": 13.2,
                        "business_relation": "first_payment_default",
                        "business_confidence": float(
                            (
                                matches[status_index].confidence
                                + matches[tenure_index].confidence
                            )
                            / 2.0
                        ),
                    }
                )

    specs.sort(key=lambda item: float(item["priority"]), reverse=True)
    return specs[: int(cap)]


def _dominant(values: list[str], fallback: str) -> str:
    if not values:
        return fallback
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return max(counts, key=lambda value: (counts[value], value))


def _window_inputs(group, months: int) -> list[int] | None:
    by_period = {
        int(period): int(index)
        for period, index in zip(group.periods, group.inputs, strict=True)
    }
    needed = list(range(1, int(months) + 1))
    if not all(period in by_period for period in needed):
        return None
    return [by_period[period] for period in needed]


def _aggregate_operations(concept: str, role: str, months: int) -> tuple[tuple[str, str, float], ...]:
    if concept in {"account_status"} or role == "status":
        ops: list[tuple[str, str, float]] = [
            ("minimum", "best", 12.1),
            ("maximum", "worst", 12.3),
        ]
        if concept == "delinquency_status":
            if months == 3:
                ops.extend(
                    [
                        ("count_equal_one", "count_eq_1", 12.0),
                        ("count_ge_one", "count_ge_1", 12.1),
                    ]
                )
            elif months == 6:
                ops.extend(
                    [
                        ("count_equal_one", "count_eq_1", 11.8),
                        ("count_ge_two", "count_ge_2", 12.0),
                        ("count_ge_three", "count_ge_3", 12.0),
                    ]
                )
        return tuple(ops)

    if role == "flag":
        return (("nonzero_count", "event_count", 12.0),)


    if role == "count":
        if months not in {3, 6}:
            return ()
        return (
            ("sum", "total", 11.8),
            ("mean", "average", 11.2),
            ("nonzero_count", "active_months", 11.0),
        )

    if concept in {"minimum_balance"}:
        return (("minimum", "minimum", 12.0),) if months in {3, 6} else ()
    if concept in {"maximum_balance"}:
        return (("maximum", "maximum", 12.0),) if months in {3, 6} else ()
    if concept in {"credit_limit", "customer_assets"}:
        return (
            ("minimum", "minimum", 11.7),
            ("maximum", "maximum", 11.9),
        )
    if concept == "arrears":
        return (("mean", "average", 11.8),) if months == 6 else ()
    if concept == "current_balance":
        return (("mean", "average", 12.0),) if months in {3, 6} else ()
    if concept in {"payment_due"}:
        return (("mean", "average", 11.8),) if months == 3 else ()
    if concept in {
        "payment",
        "cash_advance",
        "debit",
        "credit",
        "amount",
    } or role in {"amount", "payment"}:
        return (("mean", "average", 11.5),) if months in {3, 6} else ()
    return ()


def plan_business_window_features(
    names: list[str],
    roles: list[str],
    unique_counts: list[int],
    rows: int,
    *,
    windows: tuple[int, ...] = (3, 6, 12),
    max_features: int | None = None,
) -> tuple[list[dict[str, object]], set[str]]:
    """Create bounded business aggregates over recognized monthly series.

    Only L3M/L6M/L12M-style windows with complete month coverage are considered.
    The operation family depends on the economic concept: statuses get extrema,
    activity variables get counts/sums, and monetary variables get averages.
    """

    from .temporal import detect_temporal_groups

    groups = detect_temporal_groups(names, min_points=3)
    if not groups:
        return [], set()

    specs: list[dict[str, object]] = []
    covered: set[str] = set()
    group_meta: list[tuple[object, str, str, float]] = []

    for group in groups:
        member_roles = [str(roles[index]) for index in group.inputs]
        role = _dominant(member_roles, "numeric")
        member_concepts = [
            infer_business_concept(names[index], roles[index])
            for index in group.inputs
        ]
        recognized = [match for match in member_concepts if match.concept != "unknown"]
        concept = _dominant(
            [match.concept for match in recognized],
            "unknown",
        )
        confidence = (
            float(sum(match.confidence for match in recognized) / len(recognized))
            if recognized
            else 0.0
        )

        relevant_role = role in {
            "amount",
            "balance",
            "limit",
            "payment",
            "payment_due",
            "arrears",
            "count",
            "status",
            "flag",
        }
        if concept == "unknown" and not relevant_role:
            continue

        covered.add(str(group.name))
        group_meta.append((group, concept, role, confidence))
        for months in windows:
            inputs = _window_inputs(group, months)
            if inputs is None:
                continue
            for operator, label, priority in _aggregate_operations(
                concept,
                role,
                months,
            ):
                specs.append(
                    {
                        "name": f"{group.name}_l{months}m_{label}",
                        "family": "business_window",
                        "operator": operator,
                        "inputs": inputs,
                        "depth": 1,
                        "estimated_cardinality": min(
                            max(int(rows), 1),
                            max(int(unique_counts[index]) for index in inputs),
                        ),
                        "output_kind": "numeric",
                        "priority": float(priority + 0.5 * confidence),
                        "business_relation": f"{concept}_{label}_l{months}m",
                        "business_confidence": confidence,
                        "window_months": int(months),
                    }
                )

    # Current-vs-history ratios are computed in one fused sum-ratio operation.
    # Repeating the current numerator N times gives N*current/sum(window),
    # which is exactly current/mean(window), without materialising the mean.
    for group, concept, _role, confidence in group_meta:
        if concept == "current_balance":
            allowed_windows = {3, 6}
        elif concept == "arrears":
            allowed_windows = {6}
        else:
            continue
        by_period = {
            int(period): int(index)
            for period, index in zip(group.periods, group.inputs, strict=True)
        }
        current_index = by_period.get(1)
        if current_index is None:
            continue
        for months in windows:
            if months not in allowed_windows:
                continue
            window_inputs = _window_inputs(group, months)
            if window_inputs is None:
                continue
            specs.append(
                {
                    "name": f"{group.name}_current_over_l{months}m_average",
                    "family": "business_window_ratio",
                    "operator": "sum_ratio",
                    "inputs": [current_index] * months + window_inputs,
                    "depth": 2,
                    "estimated_cardinality": min(
                        max(int(rows), 1),
                        max(int(unique_counts[index]) for index in window_inputs),
                    ),
                    "output_kind": "numeric",
                    "priority": float(12.1 + 0.5 * confidence),
                    "business_relation": f"{concept}_current_to_average_l{months}m",
                    "business_confidence": confidence,
                    "window_months": int(months),
                }
            )

    # Ratios over windows use sums of numerator and denominator series. This
    # reproduces economic definitions such as average utilisation more faithfully
    # than averaging month-level ratios.
    by_concept: dict[str, list[tuple[object, str, float]]] = {}
    for group, concept, role, confidence in group_meta:
        if concept != "unknown":
            by_concept.setdefault(concept, []).append((group, role, confidence))

    for rule in _RELATIONS:
        left_groups = by_concept.get(rule.numerator, ())
        right_groups = by_concept.get(rule.denominator, ())
        if not left_groups or not right_groups:
            continue
        for left_group, left_role, left_conf in left_groups:
            for right_group, right_role, right_conf in right_groups:
                if not _relation_roles_compatible(
                    rule.label,
                    left_role,
                    right_role,
                ):
                    continue
                for months in windows:
                    if months not in {3, 6, 12}:
                        continue
                    left_inputs = _window_inputs(left_group, months)
                    right_inputs = _window_inputs(right_group, months)
                    if left_inputs is None or right_inputs is None:
                        continue
                    # Keep only catalog-style windows for relationships where
                    # longer history is economically useful.
                    if rule.label in {
                        "payment_to_statement_balance",
                        "payment_coverage",
                        "broken_promise_rate",
                        "debits_to_credits",
                    } and months not in {3, 6}:
                        continue
                    if rule.label == "cash_advance_share_of_debits" and months != 3:
                        continue
                    if rule.label == "cash_advance_to_limit" and months not in {3, 6}:
                        continue

                    confidence = (left_conf + right_conf) / 2.0
                    specs.append(
                        {
                            "name": (
                                f"{left_group.name}_over_{right_group.name}"
                                f"_l{months}m"
                            ),
                            "family": "business_window_ratio",
                            "operator": "sum_ratio",
                            "inputs": left_inputs + right_inputs,
                            "depth": 2,
                            "estimated_cardinality": min(
                                max(int(rows), 1),
                                max(
                                    max(int(unique_counts[index]) for index in left_inputs),
                                    max(int(unique_counts[index]) for index in right_inputs),
                                ),
                            ),
                            "output_kind": "numeric",
                            "priority": float(rule.priority + 0.5 * confidence),
                            "business_relation": f"{rule.label}_l{months}m",
                            "business_confidence": confidence,
                            "window_months": int(months),
                        }
                    )

    # Deduplicate by name, keeping the strongest business interpretation.
    by_name: dict[str, dict[str, object]] = {}
    for spec in specs:
        name = str(spec["name"])
        previous = by_name.get(name)
        if previous is None or float(spec["priority"]) > float(previous["priority"]):
            by_name[name] = spec
    specs = sorted(
        by_name.values(),
        key=lambda item: float(item["priority"]),
        reverse=True,
    )

    cap = max_features
    if cap is None:
        cap = min(192, max(24, 8 * math.ceil(math.sqrt(max(len(names), 1)))))
    return specs[: int(cap)], covered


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
