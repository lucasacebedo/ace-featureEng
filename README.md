# ace-featureEng

`ace-featureEng` is a performance-first feature discovery engine for tabular and temporal data. It is designed for fast experimentation: explore on a bounded discovery sample, keep only evidence-backed candidates, then execute the surviving recipe on the full dataset with Rust/Arrow/Parquet.

The default stays simple:

```python
from ace_feature_eng import AceFeatureEngineer

fe = AceFeatureEngineer()
preview = fe.preview(X_train, y_train)
print(preview)

X_train_fe = fe.fit_transform(X_train, y_train)
X_test_fe = fe.transform(X_test)
```

`AceFeatureEngineer()` automatically chooses the richest `full`, `balanced`, or `fast` plan that fits the default latency and memory budgets. If even the fast plan is unsafe, it stops **before** the expensive calculation and reports alternatives.

## Billion-scale direction

The 0.4 alpha introduces a bounded, zero-copy/streaming architecture for
billion-row research workloads. The 1B x 500 target is calibrated from small
measured runs and is never materialized merely to produce a benchmark. See
`docs/BILLION_SCALE_ARCHITECTURE.md`.

## Performance contract

Performance is treated as an engineering constraint, not a marketing number.

- no universal `100x` or `1000x` claim;
- estimate before materialization;
- bound discovery rows and candidate width;
- reuse/fuse temporal calculations;
- stream Parquet in bounded batches;
- use Rust/Rayon for the hot path;
- prefer CPU unless a measured GPU break-even gate says otherwise;
- never fail because a GPU is missing;
- never silently sacrifice validation quality to hit a latency target.

The fastest computation is the one the engine proves it does not need to run.

## Temporal mining is first-class

Columns such as `balance_m12 ... balance_m1` are detected as one chronological series and evaluated in a fused pass. Alpha.1 currently materializes a compact high-value temporal core:

- mean;
- volatility;
- linear slope;
- acceleration (mean second difference);
- momentum;
- RSI;
- current position in historical range;
- normalized maximum drawdown;
- recent / long-term mean;
- recent / previous-window mean.

Aggregate windows such as `payment_L3M`, `payment_L4-6M`, and `payment_L12M` also generate recent-vs-long and recent-vs-previous ratios/deltas.

This is intentionally smaller than a brute-force time-series library. Expensive entropy, spectral, change-point and large operator families remain benchmark/quality gated until they prove incremental value.

## Arrow and Parquet fast paths

Pandas remains a user-facing compatibility adapter, but it is no longer the intended large-data execution layer.

Any Arrow C-stream compatible table can be transformed without pandas materialization:

```python
arrow_result = fe.transform_arrow(table)
```

A fitted feature recipe can also be streamed directly from Parquet to Parquet:

```python
print(fe.preview_parquet("large_input.parquet"))

stats = fe.transform_parquet(
    "large_input.parquet",
    "large_features.parquet",
)
```

The Parquet path uses projection pushdown for fitted inputs, bounded record batches, Arrow column buffers and Rust kernels. It writes incrementally, so total file size does not determine RAM usage.

## User-controlled budgets

```python
fe = AceFeatureEngineer(
    max_wait_seconds=15,
    max_memory_mb=2048,
)
```

The default `effort="auto"` reduces search effort rather than launching a plan expected to violate the budget. The user can explicitly choose `fast`, `balanced`, or `full` when quality is worth extra latency; memory remains a hard safety boundary.

## Optional semantic planner

The deterministic planner is the default and requires no AI service.

For an optional AI-assisted search, pass a callback:

```python
fe = AceFeatureEngineer(
    planner="hybrid",
    planner_callback=my_planner,
)
```

The callback receives only a small metadata contract: task type, semantic counts, available feature families, temporal-series names/lengths and the feature budget. Raw observations are not sent. The response is a closed directive (`prioritize`, `deprioritize`, `deny`, `max_depth` and temporal-series priority); executable code and invented operators are rejected.

The AI can decide **where to search**. It never decides how arbitrary code is executed.

## Native composition with ace-varclus

```python
from sklearn.linear_model import LogisticRegression
from ace_feature_eng import make_risk_pipeline

model = make_risk_pipeline(LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
```

Intended flow:

```text
raw data
  -> ace-featureEng: discover complementary signal
  -> ace-varclus: compress redundant structure
  -> predictive model
```

## Risk Analytics knowledge without a Risk-only API

The generic engine understands numeric, categorical and temporal structures. A semantic layer additionally recognizes concepts such as balance, limit, payment, arrears, recency, status, segment and flags, enabling hypotheses such as utilization, repayment capacity, arrears burden and risk-conditioned interactions.

The core API is generic; Risk Analytics is an additional semantic advantage, not a restriction.

## Development

```bash
python -m pip install -e ".[dev]"
pytest -q
python scripts/audit_repo.py
python scripts/debug_repo.py
python scripts/approve_release.py
```

Native build:

```bash
maturin develop --release
```

See `docs/PERFORMANCE_ARCHITECTURE.md`, `docs/TEMPORAL_ENGINE.md`, `docs/PLANNER.md`, and `docs/IMPLEMENTATION_STATUS.md` for the alpha contract.

## License

MIT.
