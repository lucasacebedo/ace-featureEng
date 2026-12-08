# Implementation status — 0.3.0a1

## 0.3 generic mining and wide-table hot path

- Opaque numeric schemas such as `Attr1...AttrN` now receive a bounded generic grammar instead of producing no derived features.
- Generic hypotheses include signed-log shape, missing/positive flags, and a distributed budget of pairwise delta/ratio/product candidates.
- Candidate explosion remains bounded; discovery-sample OOF quality ranking decides which hypotheses reach full-data execution.
- Transform/calibration paths no longer recompute cardinalities they do not consume.
- Mixed wide tables batch-convert numeric columns rather than dispatching each numeric column independently.
- Binary discovery Gini uses an exact vectorized rank-sum implementation instead of repeated sklearn metric dispatch.

## Implemented

- scikit-learn-compatible `AceFeatureEngineer`;
- semantic typing for generic + Risk Analytics concepts;
- quality-first bounded candidate grammar;
- monthly temporal-series detection;
- aggregate-window detection;
- fused 10-metric temporal kernel in Python reference and Rust;
- RSI, trend, acceleration, momentum, volatility, range position and drawdown;
- bounded stratified discovery sample for binary supervised ranking;
- fold-stability penalty for univariate Gini ranking;\n- leakage-resistant OOF smoothed target-rate scoring for discrete/categorical candidates;
- deterministic categorical coding consistent across fit/transform;
- `preview()` with measured micro-calibration;
- automatic `fast` / `balanced` / `full` effort selection;
- pre-execution time and peak-memory safety gates;
- chunked pandas transform;
- Arrow C-stream native transform with `pyo3-arrow`;
- direct Parquet metadata inspection;
- projected, batched Parquet -> Parquet transform in Rust;
- sample-calibrated `preview_parquet()` including scan + feature compute + Parquet encoding;
- optional metadata-only hybrid semantic planner with a closed directive;
- native `ace-varclus` pipeline composition;
- resilient GPU discovery/fallback policy.

## Deliberately not claimed/implemented yet

- universal 100x or 1000x acceleration;
- full GPU execution of the mixed feature DAG;
- regression/multiclass target-aware quality tournament;
- incremental multivariate contribution scoring;
- predictive-redundancy scoring;
- group/time-aware inner discovery folds;
- threshold/run/autocorrelation/entropy/change-point/spectral families;
- DataFusion/Vortex/Lance production backends;
- autonomous external LLM dependency;
- persistent cross-dataset Feature Memory.

These items remain benchmark/validation gated. The alpha prioritizes a smaller reliable core over breadth.
