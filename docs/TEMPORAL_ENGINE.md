# Temporal Mining Engine

Temporal feature mining is a primary capability, not a secondary transformer.

## Detection

The alpha recognizes monthly wide-series names such as:

```text
balance_m12 ... balance_m2 balance_m1
```

`M1` is interpreted as the most recent period. Internally, inputs are reordered oldest -> newest before directional calculations.

A group requires at least four points and reasonable period coverage, reducing accidental grouping of unrelated numbered columns.

The alpha also recognizes aggregate windows such as:

```text
payment_L3M
payment_L4-6M
payment_L12M
```

## Fused metrics

A raw temporal group currently produces thirteen compact metrics in one traversal.
Inputs are ordered oldest to newest, so `M1` is the last position.

1. `mean` — mean of finite observations;
2. `volatility` — population standard deviation of finite observations;
3. `slope` — least-squares slope against observation position;
4. `minimum` — minimum finite observation;
5. `maximum` — maximum finite observation;
6. `nonzero_count` — finite observations whose absolute value exceeds `1e-12`;
7. `current_position` — newest finite value inside the observed min/max range, or `0.5` when that range is flat;
8. `momentum` — newest finite value minus oldest finite value;
9. `current_to_mean_ratio` — newest finite value divided by the series mean;
10. `recent_previous_ratio` — mean of the newest up-to-3 periods divided by the mean of the immediately preceding window. It is defined only when the series has at least six points.
11. `acceleration` — least-squares slope of adjacent first differences against the newer observation index. A missing value breaks the pair. It needs at least two differences.
12. `rsi` — relative strength of those adjacent changes: `100 - 100 / (1 + avg_gain / avg_loss)`. A flat series is `50`. A series with gains and no losses is `100`.
13. `normalized_max_drawdown` — largest `(running_peak - value) / running_peak` while the running peak is positive. The peak carries across missing values. A series that never rises above zero is `0`.

## Aggregate-window algebra

For compatible window columns the planner can create:

- recent / long ratio;
- recent - long delta;
- recent / immediately previous ratio;
- recent - immediately previous delta.

Example:

```text
payment_L3M / payment_L12M
payment_L3M / payment_L4-6M
```

## Why the first alpha is intentionally small

The research backlog includes threshold persistence, run lengths, autocorrelation, entropy, change points, peak/trough structure, spectral features and cross-series lead/lag. They are **not** enabled merely because they exist in the literature. Each family must pass:

1. incremental predictive-quality experiments;
2. stability tests;
3. compute/memory benchmark;
4. redundancy/complementarity evaluation;
5. a clean fused/native implementation path.

The objective is a smaller set of high-value operators that users can run repeatedly, not a catalogue that takes hours to finish.
