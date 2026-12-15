# Dependency baseline — 2026-12-08

The performance alpha intentionally keeps the native stack small.

Python:

- NumPy `>=2.5.5,<3`;
- pandas `>=3.1.2,<4` (compatibility/scikit-learn adapter, not the native large-data core);
- scikit-learn `>=1.9.1,<2`;
- arro3-core `>=0.9.1,<1` for lightweight Arrow output.

Build:

- maturin `>=1.16,<2`;
- PyO3 `0.30.1`;
- pyo3-arrow `0.21.0` (PyO3 0.30 / Arrow 60 line).

Rust runtime:

- Rust stable with MSRV 1.100;
- arrow-array / arrow-cast / arrow-schema `60.2` semver line;
- parquet `60.2` semver line with Arrow support;
- Rayon `1.12.0`;
- serde / serde_json `1.x`.

Optional GPU build feature:

- `gpu` enables wgpu `31.0.1` + pollster `1.0.1`;
- the standard wheel does not compile this stack because the current alpha has no benchmark-approved GPU feature kernel;
- `backend="gpu"` therefore remains a safe preference and falls back to Rust CPU when GPU support is absent.

Research/experimental candidates such as DataFusion, Vortex and Lance are not runtime dependencies until repository benchmarks demonstrate an end-to-end benefit for ace-featureEng workloads.


PyO3 linking policy:
- the deprecated `pyo3/extension-module` Cargo feature is intentionally not enabled;
- Maturin >=1.9.4 sets the extension-module build configuration only for distribution builds;
- plain `cargo test` therefore remains linkable on macOS as well as Linux/Windows.
