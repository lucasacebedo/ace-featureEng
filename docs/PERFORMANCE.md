# Performance

See [Performance architecture](PERFORMANCE_ARCHITECTURE.md) for the execution design.

## Current local regression baseline

A development-machine Python-reference sanity run on 2026-12-08 used:

```text
rows: 100,000
raw monthly history: 12 balance columns + limit
resolved backend: python reference
generated features: 64
transform wall time: ~0.57 s
```

This measurement is **not** a Rust benchmark, not a comparison with Featuretools/Feature-engine, and not a universal acceleration claim. It is included only as a regression sanity check for the current candidate/output shape.

The benchmark command is:

```bash
python benchmarks/benchmark_temporal.py --rows 100000 --months 12 --backend auto
```

## Release performance gates

Before publishing a speedup factor:

- benchmark the same feature semantics;
- record warm-up + repeated wall times;
- record peak RSS;
- report CPU/GPU, OS and dependency versions;
- validate native/reference parity;
- separate IO, discovery, selection and full transform stages;
- commit raw result JSON.

A target such as `1000x` is an engineering aspiration for selected search-heavy workloads, not a property of the library.
