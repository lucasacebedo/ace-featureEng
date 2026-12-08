# Architecture

The library is deliberately split into a thin Python API and a Rust execution core.

1. **Schema profiler** infers semantic risk roles from names, dtype, uniqueness and later data statistics.
2. **Risk Feature Grammar (RFG)** proposes transformations that are meaningful for risk analytics instead of enumerating arbitrary mathematical expressions.
3. **ACE Cardinality Guard (ACG)** estimates cardinality before materialization and rejects sparse interaction cells.
4. **Budgeted beam search** ranks candidates by risk relevance, complexity and estimated compute cost.
5. **Rust/Rayon execution** materializes approved features in parallel.
6. **wgpu planner** prefers hardware acceleration only above a break-even threshold; any GPU discovery or execution failure falls back to CPU.
7. **ace-varclus bridge** composes the generated matrix with `VarClusACE()` as the next pipeline stage.

## Why this differs from generic feature engineering

Generic libraries usually expose primitives and leave the user to choose combinations. The default here does the opposite: the search space is constrained by domain semantics and a cardinality budget. The engine is designed to discover features such as utilisation, repayment capacity, arrears burden, recency-severity interactions, trend ratios, missingness signals, and controlled segment interactions without expanding every possible Cartesian product.

## Native family contract with ace-varclus

Both projects use:

- Python 3.12+ with scikit-learn-compatible transformers;
- PyO3 + maturin;
- Rust 2024;
- Rayon for parallel CPU work;
- wgpu for Metal / Direct3D 12 / Vulkan portability;
- `backend="auto" | "rust" | "gpu" | "python"` semantics;
- resilient GPU preference with CPU fallback;
- explicit diagnostics about backend and fallback reason.

The intended pipeline is:

```text
raw mixed data -> ace-featureEng -> ace-varclus -> predictive model
```
