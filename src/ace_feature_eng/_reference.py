from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AutoConfig:
    rows: int
    cols: int
    max_depth: int
    max_features: int
    beam_width: int
    max_cardinality: int
    min_cell_rows: int
    recency_bins: int = 8
    status_bins: int = 6
    gpu_min_cells: int = 20_000_000

    @classmethod
    def resolve(cls, rows: int, cols: int) -> "AutoConfig":
        scale = math.ceil(math.sqrt(max(cols, 1)))
        max_features = min(512, max(96, 64 + 12 * scale))
        beam_width = min(96, max(24, 16 + 4 * scale))
        min_cell_rows = min(1_000, max(50, math.ceil(rows * 0.001)))
        support_cap = max(16, rows // max(1, min_cell_rows)) if rows else 16
        max_cardinality = min(256, max(16, support_cap))
        return cls(rows, cols, 4, max_features, beam_width, max_cardinality, min_cell_rows)


def infer_role(name: str, unique_count: int, is_numeric: bool) -> str:
    n = name.lower().replace("-", " ").replace("/", " ").replace("%", " ")
    def any_(words: tuple[str, ...]) -> bool:
        return any(w in n for w in words)

    if any_(("customer id", "account id", "loan id", "contract id", "identifier", "_id")):
        return "identifier"
    if any_(("segment", "region", "product type", "account type", "debt type", "purpose", "industry")):
        return "segment"
    if any_(("flag", "indicator", "known", "confirmed", "yes no", "defaulted", "trace required")) or unique_count == 2:
        return "flag"
    if any_(("months on book", "months since account opened", "account age", "years at", "tenure")):
        return "tenure"
    if any_(("days since", "months since", "time since", "recency", "since last")):
        return "recency"
    if any_(("payment due", "due amount")):
        return "payment_due"
    if any_(("arrears", "past due", "overdue")):
        return "arrears"
    if any_(("number of", "number ", "count", "times ", "frequency", "# ")):
        return "count"
    if any_(("payment", "repayment", "paid")):
        return "payment"
    if any_(("credit limit", "current limit", " limit", "facility")):
        return "limit"
    if any_(("balance", "exposure", "outstanding")):
        return "balance"
    if any_(("amount", "turnover", "income", "debit", "credit", "advance", "value of")):
        return "amount"
    if any_(("status", "delinquency", "missed payment", "worst")):
        return "status"
    if any_(("ltv", "ratio", "rate", "percent", "utilisation", "utilization")):
        return "rate"
    if any_(("score", "grade", "rating")):
        return "score"
    if any_(("term", "maturity")):
        return "term"
    if not is_numeric or 2 < unique_count <= 64:
        return "category"
    return "numeric"


def _clean(name: str) -> str:
    return "_".join("".join(ch if ch.isalnum() else " " for ch in name.lower()).split())


def _cross_cardinality(roles: list[str], uniques: list[int], cfg: AutoConfig) -> tuple[bool, int, float]:
    def k(role: str, unique: int) -> int:
        if role == "flag":
            return max(1, min(2, unique))
        if role == "status":
            return max(1, min(cfg.status_bins, unique))
        if role in {"recency", "tenure"}:
            return max(1, min(cfg.recency_bins, unique))
        if role in {"segment", "category"}:
            return max(1, min(cfg.max_cardinality, unique))
        if role == "identifier":
            return cfg.max_cardinality + 1
        return max(1, min(16, unique))

    est = 1
    for r, u in zip(roles, uniques, strict=True):
        est = min(max(cfg.rows, 1), est * k(r, u))
    budget = min(cfg.max_cardinality, max(1, cfg.rows // max(1, cfg.min_cell_rows)))
    support = cfg.rows // max(1, est)
    pressure = est / max(1, budget) * (1 + 0.15 * max(0, len(roles) - 2))
    return est <= budget and support >= cfg.min_cell_rows, est, pressure


def plan_feature_specs(names: list[str], roles: list[str], uniques: list[int], rows: int) -> list[dict[str, Any]]:
    cfg = AutoConfig.resolve(rows, len(names))
    specs: list[dict[str, Any]] = []
    amount_like = {"amount", "balance", "limit", "payment", "payment_due", "arrears"}
    cat_like = {"segment", "flag", "status", "category"}

    for i, role in enumerate(roles):
        base = _clean(names[i])
        if role in {"amount", "balance", "arrears"}:
            specs.append(dict(name=f"{base}_signed_log1p", family="shape", operator="signed_log1p", inputs=[i], depth=1, estimated_cardinality=uniques[i], output_kind="numeric", priority=5.0))
        if role in amount_like | {"count", "status", "recency"}:
            specs.append(dict(name=f"{base}_missing", family="missingness", operator="missing_flag", inputs=[i], depth=1, estimated_cardinality=2, output_kind="flag", priority=4.0))
        if role in {"recency", "tenure"}:
            specs.append(dict(name=f"{base}_bucket", family="recency", operator="recency_bucket", inputs=[i], depth=1, estimated_cardinality=cfg.recency_bins, output_kind="category_code", priority=7.0))
        if role == "status":
            specs.append(dict(name=f"{base}_severity", family="delinquency", operator="severity_bucket", inputs=[i], depth=1, estimated_cardinality=cfg.status_bins, output_kind="category_code", priority=8.0))
        if role in amount_like | {"count", "status"}:
            specs.append(dict(name=f"{base}_positive", family="flags", operator="positive_flag", inputs=[i], depth=1, estimated_cardinality=2, output_kind="flag", priority=3.0))

    def ratio_allowed(a: str, b: str) -> bool:
        return (a, b) in {
            ("balance", "limit"), ("balance", "balance"), ("payment", "balance"),
            ("payment", "payment_due"), ("arrears", "balance"), ("amount", "balance"),
            ("amount", "amount"), ("count", "count"), ("rate", "rate"),
        }

    def pair_priority(a: str, b: str) -> float:
        p = {frozenset(("balance", "limit")): 10.0, frozenset(("payment", "balance")): 9.5,
             frozenset(("payment", "payment_due")): 9.5, frozenset(("arrears", "balance")): 9.0,
             frozenset(("recency", "status")): 8.5, frozenset(("segment", "status")): 8.5,
             frozenset(("segment", "recency")): 8.0, frozenset(("segment", "flag")): 7.5,
             frozenset(("flag", "amount")): 7.5}
        return p.get(frozenset((a, b)), 1.0)

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = roles[i], roles[j]
            pr = pair_priority(a, b)
            if ratio_allowed(a, b) or ratio_allowed(b, a):
                num, den = (i, j) if ratio_allowed(a, b) else (j, i)
                specs.extend([
                    dict(name=f"{_clean(names[num])}_over_{_clean(names[den])}", family="ratios", operator="safe_ratio", inputs=[num, den], depth=2, estimated_cardinality=min(uniques[num], uniques[den]), output_kind="numeric", priority=pr + 1),
                    dict(name=f"{_clean(names[num])}_minus_{_clean(names[den])}", family="deltas", operator="difference", inputs=[num, den], depth=2, estimated_cardinality=uniques[num] + uniques[den], output_kind="numeric", priority=pr),
                ])
            if all(r in cat_like | {"recency", "tenure"} for r in (a, b)):
                ok, est, pressure = _cross_cardinality([a, b], [uniques[i], uniques[j]], cfg)
                if ok:
                    specs.append(dict(name=f"{_clean(names[i])}_x_{_clean(names[j])}", family="controlled_cross", operator="cross_hash", inputs=[i, j], depth=2, estimated_cardinality=est, output_kind="category_code", priority=pr - pressure))
            if (a == "flag" and b in amount_like) or (b == "flag" and a in amount_like):
                specs.append(dict(name=f"{_clean(names[i])}_times_{_clean(names[j])}", family="amount_flag", operator="product", inputs=[i, j], depth=2, estimated_cardinality=min(max(rows, 1), uniques[i] * uniques[j]), output_kind="numeric", priority=7.5))

    amounts = [i for i, r in enumerate(roles) if r in amount_like]
    flags = [i for i, r in enumerate(roles) if r == "flag"]
    recencies = [i for i, r in enumerate(roles) if r in {"recency", "tenure"}]
    segments = [i for i, r in enumerate(roles) if r == "segment"]
    for a in amounts[: min(8, cfg.beam_width)]:
        for f in flags[:4]:
            for r in recencies[:4]:
                for g in segments[:4]:
                    ok, est, pressure = _cross_cardinality(
                        ["category", "flag", "category", "segment"],
                        [4, min(2, uniques[f]), 4, min(8, uniques[g])],
                        cfg,
                    )
                    if ok:
                        specs.append(dict(
                            name=f"{_clean(names[a])}_x_{_clean(names[f])}_x_{_clean(names[r])}_x_{_clean(names[g])}",
                            family="risk_composite", operator="cross_hash", inputs=[a, f, r, g],
                            depth=4, estimated_cardinality=est, output_kind="category_code",
                            priority=9.0 - pressure,
                        ))

    specs.sort(key=lambda s: s["priority"], reverse=True)
    return specs[: cfg.max_features]


def _encode_frame(frame: pd.DataFrame) -> tuple[np.ndarray, list[int], dict[str, dict[int, Any]]]:
    cols: list[np.ndarray] = []
    uniques: list[int] = []
    maps: dict[str, dict[int, Any]] = {}
    for name in frame.columns:
        s = frame[name]
        uniques.append(int(s.nunique(dropna=True)))
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            cols.append(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan))
        else:
            codes, cats = pd.factorize(s.astype("string"), sort=True, use_na_sentinel=True)
            arr = codes.astype(np.float64)
            arr[codes < 0] = np.nan
            cols.append(arr)
            maps[name] = {i: value for i, value in enumerate(cats.tolist())}
    return np.column_stack(cols) if cols else np.empty((len(frame), 0)), uniques, maps


def _cross_hash(values: np.ndarray) -> np.ndarray:
    result = np.empty(values.shape[0], dtype=np.float64)
    for i, row in enumerate(values):
        h = hashlib.blake2b(digest_size=8, person=b"aceFEng")
        h.update(np.asarray(row, dtype=np.float64).tobytes())
        result[i] = int.from_bytes(h.digest(), "little") & ((1 << 52) - 1)
    return result


def transform_reference(matrix: np.ndarray, specs: list[dict[str, Any]]) -> np.ndarray:
    out = np.empty((matrix.shape[0], len(specs)), dtype=np.float64)
    eps = 1e-12
    for j, spec in enumerate(specs):
        inputs = spec["inputs"]
        op = spec["operator"]
        a = matrix[:, inputs[0]]
        if op == "safe_ratio":
            b = matrix[:, inputs[1]]
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.where(np.isfinite(a) & np.isfinite(b) & (np.abs(b) > eps), a / b, np.nan)
        elif op == "difference":
            y = a - matrix[:, inputs[1]]
        elif op == "product":
            y = a * matrix[:, inputs[1]]
        elif op == "signed_log1p":
            y = np.sign(a) * np.log1p(np.abs(a))
        elif op == "positive_flag":
            y = (np.isfinite(a) & (a > 0)).astype(np.float64)
        elif op == "missing_flag":
            y = (~np.isfinite(a)).astype(np.float64)
        elif op == "recency_bucket":
            z = np.where(np.isfinite(a) & (a > 0), np.floor(np.log2(1 + np.maximum(a, 0))), 0)
            y = np.clip(z, 0, 7).astype(np.float64)
            y[~np.isfinite(a)] = 8
        elif op == "severity_bucket":
            y = np.clip(np.floor(np.maximum(a, 0)), 0, 5)
            y[~np.isfinite(a)] = 6
        elif op == "cross_hash":
            y = _cross_hash(matrix[:, inputs])
        else:
            raise ValueError(f"Unsupported operator: {op}")
        out[:, j] = y
    return out
