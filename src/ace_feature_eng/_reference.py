from __future__ import annotations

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
    def resolve(cls, rows: int, cols: int) -> AutoConfig:
        scale = math.ceil(math.sqrt(max(cols, 1)))
        breadth_floor = min(4_096, 2 * max(cols, 1))
        max_features = min(
            4_096,
            max(128, 96 + 16 * scale, breadth_floor),
        )
        beam_width = min(128, max(32, 24 + 4 * scale))
        min_cell_rows = min(250, max(10, math.ceil(rows * 0.0002)))
        support_cap = max(64, rows // max(1, min_cell_rows)) if rows else 64
        max_cardinality = min(4_096, max(128, support_cap))
        return cls(rows, cols, 4, max_features, beam_width, max_cardinality, min_cell_rows)


def infer_role(name: str, unique_count: int, is_numeric: bool) -> str:
    n = (
        name.lower()
        .replace("-", " ")
        .replace("_", " ")
        .replace("/", " ")
        .replace("%", " ")
        .replace(".", " ")
    )

    def any_(words: tuple[str, ...]) -> bool:
        return any(w in n for w in words)

    if any_(("customer id", "account id", "loan id", "contract id", "identifier", "_id")):
        return "identifier"
    if any_(("segment", "region", "product type", "account type", "debt type", "purpose", "industry")):
        return "segment"
    if any_(("flag", "indicator", "known", "confirmed", "yes no", "defaulted", "trace required")):
        return "flag"
    if any_(("months on book", "months since account opened", "account age", "years at", "tenure")):
        return "tenure"
    if any_(("days since", "months since", "time since", "recency", "since last")):
        return "recency"
    if any_(
        (
            "date",
            "date of birth",
            "dob",
            "expiry",
            "expiration",
            "timestamp",
            "as of",
            "asof",
            "snapshot",
            "reporting date",
            "run date",
            "extract date",
        )
    ):
        return "date"
    if any_(("payment due", "due amount")):
        return "payment_due"
    if any_(("arrears", "past due", "overdue")):
        return "arrears"
    if any_((
        "number of",
        "number ",
        "num ",
        "num days",
        "nbr ",
        "no promises",
        "count",
        "times ",
        "frequency",
        "# ",
    )):
        return "count"
    if any_(("status", "delinquency", "missed payment", "worst")):
        return "status"
    if any_(("score", "grade", "rating")):
        return "score"
    if any_(("ltv", "ratio", "rate", "percent", "utilisation", "utilization")):
        return "rate"
    if any_(("term", "maturity")):
        return "term"
    if any_(("payment", "repayment", "paid")):
        return "payment"
    if any_(("credit limit", "current limit", " limit", "facility")):
        return "limit"
    if any_(("balance transfer", "balance transfers")):
        return "amount"
    if any_(("balance", "exposure", "outstanding")):
        return "balance"
    if any_((
        "amount",
        "turnover",
        "income",
        "debit",
        "credit",
        "advance",
        "value of",
        "value ",
        "purchase",
        "transfer",
        "cheque",
        "asset",
    )):
        return "amount"
    if unique_count == 2:
        return "flag"
    if not is_numeric or 2 < unique_count <= 64:
        return "category"
    return "numeric"


def _clean(name: str) -> str:
    return "_".join("".join(ch if ch.isalnum() else " " for ch in name.lower()).split())


def _cross_cardinality(
    roles: list[str], uniques: list[int], cfg: AutoConfig
) -> tuple[bool, int, float]:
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
        return max(1, min(32, unique))

    est = 1
    for role, unique in zip(roles, uniques, strict=True):
        est = min(max(cfg.rows, 1), est * k(role, unique))
    support = cfg.rows // max(1, est)
    pressure = est / max(1, cfg.max_cardinality) * (1 + 0.15 * max(0, len(roles) - 2))
    return est <= cfg.max_cardinality and support >= cfg.min_cell_rows, est, pressure


def plan_feature_specs(
    names: list[str], roles: list[str], uniques: list[int], rows: int
) -> list[dict[str, Any]]:
    cfg = AutoConfig.resolve(rows, len(names))
    specs: list[dict[str, Any]] = []
    amount_like = {"amount", "balance", "limit", "payment", "payment_due", "arrears"}
    cat_like = {"segment", "flag", "status", "category"}

    for i, role in enumerate(roles):
        base = _clean(names[i])
        if role in {"amount", "balance", "arrears", "numeric"}:
            priority = 5.0 if role != "numeric" else 4.5
            specs.append(dict(name=f"{base}_signed_log1p", family="shape", operator="signed_log1p", inputs=[i], depth=1, estimated_cardinality=uniques[i], output_kind="numeric", priority=priority))
        if role in amount_like | {"count", "status", "recency", "numeric"}:
            missing_priority = 2.5 if role == "numeric" else 4.0
            specs.append(dict(name=f"{base}_missing", family="missingness", operator="missing_flag", inputs=[i], depth=1, estimated_cardinality=2, output_kind="flag", priority=missing_priority))
        if role in {"recency", "tenure"}:
            specs.append(dict(name=f"{base}_bucket", family="recency", operator="recency_bucket", inputs=[i], depth=1, estimated_cardinality=cfg.recency_bins, output_kind="category_code", priority=7.0))
        if role == "status":
            specs.append(dict(name=f"{base}_severity", family="delinquency", operator="severity_bucket", inputs=[i], depth=1, estimated_cardinality=cfg.status_bins, output_kind="category_code", priority=8.0))
        if role in amount_like | {"count", "status"}:
            specs.append(dict(name=f"{base}_positive", family="flags", operator="positive_flag", inputs=[i], depth=1, estimated_cardinality=2, output_kind="flag", priority=3.0))

    def pair_priority(a: str, b: str) -> float:
        priorities = {
            frozenset(("balance", "limit")): 10.0,
            frozenset(("payment", "balance")): 9.5,
            frozenset(("payment", "payment_due")): 9.5,
            frozenset(("arrears", "balance")): 9.0,
            frozenset(("recency", "status")): 8.5,
            frozenset(("segment", "status")): 8.5,
            frozenset(("segment", "recency")): 8.0,
            frozenset(("segment", "flag")): 7.5,
            frozenset(("flag", "amount")): 7.5,
        }
        return priorities.get(frozenset((a, b)), 1.0)

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = roles[i], roles[j]
            priority = pair_priority(a, b)
            if priority >= 7.5 and all(
                role in cat_like | {"recency", "tenure"} for role in (a, b)
            ):
                ok, est, pressure = _cross_cardinality(
                    [a, b], [uniques[i], uniques[j]], cfg
                )
                if ok:
                    specs.append(
                        dict(
                            name=f"{_clean(names[i])}_x_{_clean(names[j])}",
                            family="controlled_cross",
                            operator="cross_hash",
                            inputs=[i, j],
                            depth=2,
                            estimated_cardinality=est,
                            output_kind="category_code",
                            priority=priority - pressure,
                        )
                    )
            if (a == "flag" and b in amount_like) or (
                b == "flag" and a in amount_like
            ):
                specs.append(
                    dict(
                        name=f"{_clean(names[i])}_times_{_clean(names[j])}",
                        family="amount_flag",
                        operator="product",
                        inputs=[i, j],
                        depth=2,
                        estimated_cardinality=min(
                            max(rows, 1), uniques[i] * uniques[j]
                        ),
                        output_kind="numeric",
                        priority=7.5,
                    )
                )

    specs.sort(key=lambda spec: spec["priority"], reverse=True)
    return specs[: cfg.max_features]


_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_CODE_MASK = (1 << 52) - 1


def _stable_string_code(value: str) -> float:
    state = _FNV_OFFSET
    for byte in value.encode("utf-8"):
        state ^= byte
        state = (state * _FNV_PRIME) & ((1 << 64) - 1)
    return float(state & _CODE_MASK)


def _matrix_only(frame: pd.DataFrame) -> np.ndarray:
    """Encode values without recomputing cardinalities."""
    if frame.shape[1] == 0:
        return np.empty((len(frame), 0), dtype=np.float64)
    if all(
        pd.api.types.is_numeric_dtype(frame[name])
        and not pd.api.types.is_bool_dtype(frame[name])
        for name in frame.columns
    ):
        matrix = frame.to_numpy(dtype=np.float64, copy=False)
        # pandas commonly exposes homogeneous blocks as Fortran-contiguous.
        # Keep the zero-copy fast path for C layout, otherwise normalize once
        # before crossing the Rust FFI boundary.
        return matrix if matrix.flags.c_contiguous else np.ascontiguousarray(matrix)
    matrix = np.empty((len(frame), frame.shape[1]), dtype=np.float64)
    numeric_positions = [
        j
        for j, name in enumerate(frame.columns)
        if pd.api.types.is_numeric_dtype(frame[name])
        and not pd.api.types.is_bool_dtype(frame[name])
    ]
    numeric_position_set = set(numeric_positions)
    if numeric_positions:
        numeric_frame = frame.iloc[:, numeric_positions]
        matrix[:, numeric_positions] = numeric_frame.to_numpy(
            dtype=np.float64,
            copy=False,
            na_value=np.nan,
        )

    for j, name in enumerate(frame.columns):
        if j in numeric_position_set:
            continue
        series = frame[name]
        if pd.api.types.is_bool_dtype(series):
            matrix[:, j] = series.astype("boolean").to_numpy(
                dtype=np.float64,
                na_value=np.nan,
            )
        else:
            column = matrix[:, j]
            codes, uniques = pd.factorize(
                series,
                sort=False,
                use_na_sentinel=True,
            )
            column[codes < 0] = np.nan
            present = codes >= 0
            if np.any(present):
                # Factorize the native dtype and stringify only distinct values.
                # Emitted stable FNV codes remain unchanged while avoiding a
                # full-column StringDtype allocation.
                unique_codes = np.fromiter(
                    (_stable_string_code(str(value)) for value in uniques),
                    dtype=np.float64,
                    count=len(uniques),
                )
                column[present] = unique_codes[codes[present]]
    return matrix


def _encode_frame(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, list[int], dict[str, dict[int, Any]]]:
    """Encode a bounded frame deterministically for native/reference execution.

    Numeric values stay numeric, booleans become 0/1, and other scalar values use
    a stable 52-bit FNV-1a code. Unlike per-frame factorization this cannot silently
    change category codes between fit and transform. Missing values remain NaN.
    """
    cols: list[np.ndarray] = []
    uniques: list[int] = []
    maps: dict[str, dict[int, Any]] = {}
    for name in frame.columns:
        series = frame[name]
        uniques.append(int(series.nunique(dropna=True)))
        if pd.api.types.is_bool_dtype(series):
            string_values = series.astype("boolean")
            arr = string_values.to_numpy(dtype=np.float64, na_value=np.nan)
            cols.append(arr)
        elif pd.api.types.is_numeric_dtype(series):
            cols.append(pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan))
        else:
            arr = np.empty(len(series), dtype=np.float64)
            codes, unique_values = pd.factorize(
                series,
                sort=False,
                use_na_sentinel=True,
            )
            arr[codes < 0] = np.nan
            present = codes >= 0
            if np.any(present):
                unique_codes = np.fromiter(
                    (_stable_string_code(str(value)) for value in unique_values),
                    dtype=np.float64,
                    count=len(unique_values),
                )
                arr[present] = unique_codes[codes[present]]
            cols.append(arr)
    matrix = np.column_stack(cols) if cols else np.empty((len(frame), 0))
    return matrix, uniques, maps


def _splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return value ^ (value >> 31)


def _cross_bucket(value: float, bins: int = 16) -> int:
    if not np.isfinite(value):
        return bins
    if value <= 0.0:
        return 0
    return min(int(np.floor(np.log1p(value) * np.log2(np.e))), bins - 1)


def _cross_hash(values: np.ndarray) -> np.ndarray:
    result = np.empty(values.shape[0], dtype=np.float64)
    for i, row in enumerate(values):
        state = 0xA0761D6478BD642F
        for position, current in enumerate(row):
            if np.isfinite(current):
                bits = int(np.float64(current).view(np.uint64))
                rotation = (position * 7) % 64
                rotated = ((bits << rotation) | (bits >> ((64 - rotation) % 64))) & ((1 << 64) - 1)
                token = _cross_bucket(abs(float(current)), 16) ^ rotated
            else:
                token = 0xDEADBEEFCAFEBABE
            state = _splitmix64(state ^ token ^ position)
        result[i] = float(state & _CODE_MASK)
    return result


def transform_reference(matrix: np.ndarray, specs: list[dict[str, Any]]) -> np.ndarray:
    out = np.empty((matrix.shape[0], len(specs)), dtype=np.float64)
    eps = 1e-12
    for j, spec in enumerate(specs):
        inputs = spec["inputs"]
        op = spec["operator"]
        a = matrix[:, inputs[0]]
        if op == "identity":
            y = a
        elif op == "safe_ratio":
            b = matrix[:, inputs[1]]
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.where(np.isfinite(a) & np.isfinite(b) & (np.abs(b) > eps), a / b, np.nan)
        elif op == "difference":
            y = a - matrix[:, inputs[1]]
        elif op == "product":
            y = a * matrix[:, inputs[1]]
        elif op in {"mean", "sum", "minimum", "maximum", "nonzero_count"}:
            values = matrix[:, inputs]
            finite = np.isfinite(values)
            observed = finite.sum(axis=1)
            safe = np.where(finite, values, 0.0)
            if op == "mean":
                y = np.divide(
                    safe.sum(axis=1),
                    observed,
                    out=np.full(matrix.shape[0], np.nan),
                    where=observed > 0,
                )
            elif op == "sum":
                y = safe.sum(axis=1)
                y[observed == 0] = np.nan
            elif op == "minimum":
                y = np.min(np.where(finite, values, np.inf), axis=1)
                y[observed == 0] = np.nan
            elif op == "maximum":
                y = np.max(np.where(finite, values, -np.inf), axis=1)
                y[observed == 0] = np.nan
            else:
                y = np.sum(finite & (np.abs(values) > eps), axis=1).astype(float)
                y[observed == 0] = np.nan
        elif op == "sum_ratio":
            if len(inputs) < 2 or len(inputs) % 2:
                y = np.full(matrix.shape[0], np.nan)
            else:
                split = len(inputs) // 2
                num = matrix[:, inputs[:split]]
                den = matrix[:, inputs[split:]]
                num_finite = np.isfinite(num)
                den_finite = np.isfinite(den)
                num_count = num_finite.sum(axis=1)
                den_count = den_finite.sum(axis=1)
                num_sum = np.where(num_finite, num, 0.0).sum(axis=1)
                den_sum = np.where(den_finite, den, 0.0).sum(axis=1)
                valid = (num_count > 0) & (den_count > 0) & (np.abs(den_sum) > eps)
                y = np.divide(
                    num_sum,
                    den_sum,
                    out=np.full(matrix.shape[0], np.nan),
                    where=valid,
                )
        elif op in {"count_equal_one", "count_ge_one", "count_ge_two", "count_ge_three"}:
            values = matrix[:, inputs]
            finite = np.isfinite(values)
            observed = finite.sum(axis=1)
            if op == "count_equal_one":
                hits = finite & (np.abs(values - 1.0) <= eps)
            else:
                threshold = {
                    "count_ge_one": 1.0,
                    "count_ge_two": 2.0,
                    "count_ge_three": 3.0,
                }[op]
                hits = finite & (values >= threshold)
            y = hits.sum(axis=1).astype(float)
            y[observed == 0] = np.nan
        elif op == "first_payment_default":
            if len(inputs) < 2:
                y = np.full(matrix.shape[0], np.nan)
            else:
                delinquency = matrix[:, inputs[0]]
                tenure_months = matrix[:, inputs[1]]
                valid = np.isfinite(delinquency) & np.isfinite(tenure_months)
                y = np.full(matrix.shape[0], np.nan)
                y[valid] = (
                    (delinquency[valid] > 0)
                    & (np.abs(tenure_months[valid] - 1.0) <= eps)
                ).astype(np.float64)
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
