from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

_MONTH_PATTERNS = (
    re.compile(r"^(?P<base>.+?)[ _-](?:m|month)[ _-]?(?P<period>\d{1,2})$", re.I),
    re.compile(r"^(?P<base>.+?)[ _-](?P<period>\d{1,2})m[ _-]?ago$", re.I),
    re.compile(r"^(?P<base>.+?)[ _-](?P<period>\d{1,2})[ _-]?months?[ _-]?ago$", re.I),
)
_WINDOW_PATTERNS = (
    re.compile(r"^(?P<base>.+?)[ _-]l(?P<start>\d+)(?:[ _-]?(?:to|-)[ _-]?(?P<end>\d+))?m$", re.I),
    re.compile(r"^(?P<base>.+?)[ _-](?P<start>\d+)(?:[ _-]?(?:to|-)[ _-]?(?P<end>\d+))?[ _-]?months?$", re.I),
)


@dataclass(frozen=True)
class TemporalGroup:
    name: str
    inputs: tuple[int, ...]
    periods: tuple[int, ...]

    def as_dict(self) -> dict[str, object]:
        return {"name": self.name, "inputs": list(self.inputs), "periods": list(self.periods)}


@dataclass(frozen=True)
class WindowColumn:
    base: str
    index: int
    start: int
    end: int

    @property
    def width(self) -> int:
        return self.end - self.start + 1

    @property
    def is_recent(self) -> bool:
        return self.start == 1


def _normalize_base(value: str) -> str:
    return " ".join(re.sub(r"[_-]+", " ", value.strip().lower()).split())


def _slug(value: str) -> str:
    return "_".join(re.sub(r"[^a-zA-Z0-9]+", " ", value.lower()).split())


def _parse_month(name: str) -> tuple[str, int] | None:
    for pattern in _MONTH_PATTERNS:
        match = pattern.match(name.strip())
        if match:
            period = int(match.group("period"))
            if 1 <= period <= 60:
                return _normalize_base(match.group("base")), period
    return None


def _parse_window(name: str) -> WindowColumn | None:
    raw = name.strip()
    for pattern in _WINDOW_PATTERNS:
        match = pattern.match(raw)
        if not match:
            continue
        raw_start = int(match.group("start"))
        raw_end = match.group("end")
        if raw_end is None:
            start, end = 1, raw_start
        else:
            start, end = raw_start, int(raw_end)
        if start <= 0 or end < start or end > 120:
            continue
        return WindowColumn(_normalize_base(match.group("base")), -1, start, end)
    return None


def detect_temporal_groups(names: Iterable[str], min_points: int = 4) -> list[TemporalGroup]:
    grouped: dict[str, list[tuple[int, int]]] = {}
    for index, name in enumerate(names):
        parsed = _parse_month(str(name))
        if parsed is None:
            continue
        base, period = parsed
        grouped.setdefault(base, []).append((period, index))

    out: list[TemporalGroup] = []
    for base, items in grouped.items():
        dedup = {period: index for period, index in items}
        if len(dedup) < min_points:
            continue
        periods_desc = sorted(dedup, reverse=True)
        span = periods_desc[0] - periods_desc[-1] + 1
        coverage = len(periods_desc) / max(span, 1)
        if coverage < 0.6:
            continue
        out.append(
            TemporalGroup(
                name=_slug(base),
                inputs=tuple(dedup[p] for p in periods_desc),
                periods=tuple(periods_desc),
            )
        )
    return sorted(out, key=lambda g: (g.name, g.periods))


def detect_window_columns(names: Iterable[str]) -> list[WindowColumn]:
    out: list[WindowColumn] = []
    for index, name in enumerate(names):
        parsed = _parse_window(str(name))
        if parsed is not None:
            out.append(WindowColumn(parsed.base, index, parsed.start, parsed.end))
    return out


def plan_window_features(names: list[str]) -> list[dict[str, object]]:
    windows = detect_window_columns(names)
    by_base: dict[str, list[WindowColumn]] = {}
    for item in windows:
        by_base.setdefault(item.base, []).append(item)

    specs: list[dict[str, object]] = []
    for base, items in by_base.items():
        recent = sorted((x for x in items if x.is_recent), key=lambda x: x.end)
        previous = sorted((x for x in items if not x.is_recent), key=lambda x: (x.start, x.end))
        if not recent:
            continue
        short = recent[0]
        long_candidates = [x for x in recent if x.end > short.end]
        if long_candidates:
            long = long_candidates[-1]
            specs.extend(_ratio_delta_specs(base, short, long, "recent_long", priority=11.0))
        prev_candidates = [x for x in previous if x.start == short.end + 1]
        if prev_candidates:
            prev = min(prev_candidates, key=lambda x: abs(x.width - short.width))
            specs.extend(_ratio_delta_specs(base, short, prev, "recent_previous", priority=11.5))
    return specs


def _ratio_delta_specs(
    base: str,
    left: WindowColumn,
    right: WindowColumn,
    label: str,
    *,
    priority: float,
) -> list[dict[str, object]]:
    stem = _slug(base)
    return [
        {
            "name": f"{stem}_{label}_ratio",
            "family": "temporal_window",
            "operator": "safe_ratio",
            "inputs": [left.index, right.index],
            "depth": 2,
            "estimated_cardinality": 0,
            "output_kind": "numeric",
            "priority": priority,
        },
        {
            "name": f"{stem}_{label}_delta",
            "family": "temporal_window",
            "operator": "difference",
            "inputs": [left.index, right.index],
            "depth": 2,
            "estimated_cardinality": 0,
            "output_kind": "numeric",
            "priority": priority - 0.2,
        },
    ]


TEMPORAL_METRICS: tuple[str, ...] = (
    "mean",
    "volatility",
    "slope",
    "acceleration",
    "momentum",
    "rsi",
    "current_position",
    "max_drawdown",
    "recent_long_ratio",
    "recent_previous_ratio",
)


def temporal_feature_names(groups: Iterable[TemporalGroup]) -> list[str]:
    return [f"{group.name}_{metric}" for group in groups for metric in TEMPORAL_METRICS]


def transform_temporal_reference(matrix: np.ndarray, groups: list[TemporalGroup]) -> np.ndarray:
    if not groups:
        return np.empty((matrix.shape[0], 0), dtype=np.float64)
    output = np.empty((matrix.shape[0], len(groups) * len(TEMPORAL_METRICS)), dtype=np.float64)
    column = 0
    for group in groups:
        values = matrix[:, group.inputs]
        metrics = _group_metrics(values)
        for metric in TEMPORAL_METRICS:
            output[:, column] = metrics[metric]
            column += 1
    return output


def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full(num.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-12)
    out[valid] = num[valid] / den[valid]
    return out


def _group_metrics(values: np.ndarray) -> dict[str, np.ndarray]:
    rows, width = values.shape
    finite = np.isfinite(values)
    counts = finite.sum(axis=1)
    safe = np.where(finite, values, 0.0)
    mean = np.divide(safe.sum(axis=1), counts, out=np.full(rows, np.nan), where=counts > 0)

    centered = np.where(finite, values - mean[:, None], 0.0)
    variance = np.divide(
        np.square(centered).sum(axis=1),
        counts,
        out=np.full(rows, np.nan),
        where=counts > 0,
    )
    volatility = np.sqrt(variance)

    x = np.arange(width, dtype=np.float64)
    x2 = x * x
    n = counts.astype(np.float64)
    sum_x = np.where(finite, x, 0.0).sum(axis=1)
    sum_x2 = np.where(finite, x2, 0.0).sum(axis=1)
    sum_y = safe.sum(axis=1)
    sum_xy = np.where(finite, values * x, 0.0).sum(axis=1)
    denom = n * sum_x2 - sum_x * sum_x
    slope = np.divide(
        n * sum_xy - sum_x * sum_y,
        denom,
        out=np.full(rows, np.nan),
        where=(n >= 2) & (np.abs(denom) > 1e-12),
    )

    diffs = np.diff(values, axis=1)
    valid_diff = np.isfinite(values[:, :-1]) & np.isfinite(values[:, 1:])
    first = _first_finite(values)
    last = _last_finite(values)
    momentum = last - first

    second = np.diff(values, n=2, axis=1) if width >= 3 else np.empty((rows, 0))
    valid_second = (
        np.isfinite(values[:, :-2]) & np.isfinite(values[:, 1:-1]) & np.isfinite(values[:, 2:])
        if width >= 3
        else np.empty((rows, 0), dtype=bool)
    )
    acceleration = (
        _nanmean_rows(np.where(valid_second, second, np.nan))
        if width >= 3
        else np.full(rows, np.nan)
    )

    gains = np.where(valid_diff & (diffs > 0), diffs, 0.0).sum(axis=1)
    losses = np.where(valid_diff & (diffs < 0), -diffs, 0.0).sum(axis=1)
    steps = valid_diff.sum(axis=1)
    avg_gain = np.divide(gains, steps, out=np.zeros(rows), where=steps > 0)
    avg_loss = np.divide(losses, steps, out=np.zeros(rows), where=steps > 0)
    rsi = np.full(rows, np.nan)
    active = steps > 0
    flat = active & (avg_gain <= 1e-12) & (avg_loss <= 1e-12)
    only_gain = active & (avg_gain > 1e-12) & (avg_loss <= 1e-12)
    only_loss = active & (avg_gain <= 1e-12) & (avg_loss > 1e-12)
    mixed = active & (avg_gain > 1e-12) & (avg_loss > 1e-12)
    rsi[flat] = 50.0
    rsi[only_gain] = 100.0
    rsi[only_loss] = 0.0
    rs = np.divide(avg_gain[mixed], avg_loss[mixed])
    rsi[mixed] = 100.0 - 100.0 / (1.0 + rs)

    mins = np.min(np.where(finite, values, np.inf), axis=1)
    maxs = np.max(np.where(finite, values, -np.inf), axis=1)
    span = maxs - mins
    current_position = np.divide(
        last - mins,
        span,
        out=np.full(rows, 0.5),
        where=np.isfinite(last) & np.isfinite(span) & (span > 1e-12),
    )
    current_position[counts == 0] = np.nan

    drawdown_abs = np.zeros(rows, dtype=np.float64)
    peak = np.full(rows, -np.inf)
    for k in range(width):
        xk = values[:, k]
        valid = np.isfinite(xk)
        peak = np.where(valid, np.maximum(peak, xk), peak)
        drawdown_abs = np.where(valid, np.maximum(drawdown_abs, peak - xk), drawdown_abs)
    max_drawdown = np.divide(
        drawdown_abs,
        span,
        out=np.zeros(rows),
        where=np.isfinite(span) & (span > 1e-12),
    )
    max_drawdown[counts == 0] = np.nan

    recent_n = min(3, width)
    recent = _nanmean_rows(values[:, -recent_n:])
    long = mean
    recent_long_ratio = _safe_ratio(recent, long)
    if width >= recent_n * 2:
        previous = _nanmean_rows(values[:, -(recent_n * 2) : -recent_n])
        recent_previous_ratio = _safe_ratio(recent, previous)
    else:
        recent_previous_ratio = np.full(rows, np.nan)

    return {
        "mean": mean,
        "volatility": volatility,
        "slope": slope,
        "acceleration": acceleration,
        "momentum": momentum,
        "rsi": rsi,
        "current_position": current_position,
        "max_drawdown": max_drawdown,
        "recent_long_ratio": recent_long_ratio,
        "recent_previous_ratio": recent_previous_ratio,
    }


def _nanmean_rows(values: np.ndarray) -> np.ndarray:
    if values.shape[1] == 0:
        return np.full(values.shape[0], np.nan)
    finite = np.isfinite(values)
    counts = finite.sum(axis=1)
    sums = np.where(finite, values, 0.0).sum(axis=1)
    return np.divide(sums, counts, out=np.full(values.shape[0], np.nan), where=counts > 0)


def _first_finite(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    first_idx = np.argmax(finite, axis=1)
    out = values[np.arange(values.shape[0]), first_idx].copy()
    out[~finite.any(axis=1)] = np.nan
    return out


def _last_finite(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    rev = np.argmax(finite[:, ::-1], axis=1)
    idx = values.shape[1] - 1 - rev
    out = values[np.arange(values.shape[0]), idx].copy()
    out[~finite.any(axis=1)] = np.nan
    return out
