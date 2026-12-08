# Dependency baseline — 2026-12-08

The alpha baseline is aligned with the current ace-varclus native stack:

- Rust stable: 1.100.1 current release; MSRV declared as 1.100 for this alpha;
- PyO3: 0.30.1;
- numpy crate: 0.30.0;
- Rayon: 1.12.0;
- wgpu: 31.0.1;
- pollster: 1.0.1;
- bytemuck: 1.25.2;
- Python runtime dependencies: NumPy 2.5.5+, pandas 3.1.2+, scikit-learn 1.9.1+.

Release approval fails if this file is older than 45 days or if the automated audit detects unbounded dependency ranges inconsistent with project policy.
