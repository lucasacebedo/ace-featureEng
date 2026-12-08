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

A raw temporal group currently produces ten compact metrics in one traversal:

1. `mean` — long-run level;
2. `volatility` — population standard deviation;
3. `slope` — least-squares temporal trend;
4. `acceleration` — mean second difference;
5. `momentum` — last finite value minus first finite value;
6. `rsi` — relative-strength index of consecutive changes;
7. `current_position` — current value within historical min/max range;
8. `max_drawdown` — maximum peak-to-trough drop normalized by observed range;
9. `recent_long_ratio` — latest up-to-3-period mean / full-history mean;
10. `recent_previous_ratio` — latest up-to-3-period mean / immediately preceding window.

### RSI

For consecutive finite observations:

```math
Gain_t = max(x_t - x_{t-1}, 0)
```

```math
Loss_t = max(x_{t-1} - x_t, 0)
```

```math
RS = mean(Gain) / mean(Loss)
```

```math
RSI = 100 - 100/(1 + RS)
```

A flat series receives 50; an all-up series 100; an all-down series 0. Missing gaps do not create artificial changes across the gap.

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
