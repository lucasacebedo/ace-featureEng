# BeyondArena robustness validation

This suite is a pre-optimization gate for ace-featureEng and ace-varclus.

It uses BeyondArena-Lite: the first split of every BeyondArena dataset.  The
current public BeyondArena suite contains 142 curated datasets spanning binary,
multiclass and regression tasks; IID, temporal and grouped splits; tiny through
~1M-row datasets; low/high dimensional data; text and high-cardinality columns.

The adapter deliberately uses a Dummy predictor.  Therefore every failure and
timing is attributable to ace preprocessing / feature engineering / variable
selection rather than to a downstream ML estimator.

Run on macOS:

    ./benchmarks/run_beyondarena_smoke_mac.sh

Optional focused slices:

    ./benchmarks/run_beyondarena_smoke_mac.sh --subset lite --subset high-dim
    ./benchmarks/run_beyondarena_smoke_mac.sh --subset lite --subset high-cardinality
    ./benchmarks/run_beyondarena_smoke_mac.sh --subset lite --subset temporal
    ./benchmarks/run_beyondarena_smoke_mac.sh --subset lite --subset grouped

Outputs are written under benchmarks/results/beyondarena_<timestamp>/:
- beyondarena_smoke.jsonl: per-fit and prediction-transform diagnostics
- summary.json: failure count and compact error inventory
- tabarena_run/: TabArena runner artifacts

Acceptance gate before performance optimization:
- all materialized Lite tasks complete;
- zero ace-featureEng exceptions;
- zero ace-varclus exceptions;
- zero Python fallback caused by native layout/FFI errors;
- no shape drift between fit and transform.
