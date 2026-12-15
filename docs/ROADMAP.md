# Roadmap

## 0.3.0a1 — current

Performance and temporal core:

- bounded micro-profile and calibration;
- time/memory preflight;
- automatic effort policy;
- fused temporal core: mean, volatility, slope, extrema, nonzero count, range position, momentum, current-to-mean ratio and recent-versus-previous ratio;
- quality-first discovery sample;
- stable categorical encoding;
- chunked pandas transform;
- Arrow C-stream transform;
- Parquet projection + streaming transform;
- optional metadata-only hybrid planner;
- native parity tests and stricter CI.

## Next: only after benchmark gates

Quality:

- multivariate incremental contribution tournament;
- novelty/predictive-redundancy score;
- group-aware and time-aware inner discovery validation;
- regression/multiclass ranking.

Temporal candidates:

- RSI;
- acceleration;
- normalized maximum drawdown;
- threshold frequency/persistence;
- run lengths;
- autocorrelation;
- change-point summaries;
- cross-series lead/lag.

Execution candidates:

- DataFusion logical-plan backend;
- Vortex storage/cache backend;
- Lance iterative random-access cache;
- fused GPU kernels.

None becomes a default without demonstrating end-to-end benefit over the smaller current core.

## Later

- persistent Feature Memory across experiments;
- learned deterministic planner priors from past successes/failures;
- optional external LLM adapter implementations over the existing closed planner contract.
