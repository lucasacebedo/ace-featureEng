# Implementation status — 0.1.0a1

Implemented in alpha.1:

- semantic role inference from name, dtype and uniqueness;
- bounded risk-specific candidate grammar;
- analytical cardinality guard;
- automatic hyperparameter resolution;
- Rust CPU execution kernel with Rayon;
- PyO3/maturin bindings;
- wgpu adapter discovery and dense-transform kernel foundation;
- Python reference backend and source-checkout fallback;
- sklearn transformer contract;
- ace-varclus pipeline bridge;
- cross-platform CI definition;
- auditor / debugger / approver gates.

Not yet implemented as production behaviour:

- target-aware OOF candidate utility;
- sampled observed-cardinality estimation;
- dynamic rare-level merging;
- monotonic WOE optimisation;
- time/group-aware validation splits;
- benchmark-proven 1,000x speedup;
- complete GPU execution of the mixed grammar.
