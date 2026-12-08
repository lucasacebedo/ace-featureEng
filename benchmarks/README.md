# Benchmarks

No benchmark result is treated as a universal speed claim.

## Temporal regression

```bash
python benchmarks/benchmark_temporal.py --rows 100000 --months 12 --backend auto
```

The benchmark records absolute fit/transform time and the resolved backend. Compare backends only on the same machine and commit raw JSON when publishing a speed claim.

## Required performance matrix before a stronger release claim

Vary:

- rows: 10k, 100k, 1m, 10m;
- width: 20, 100, 500+;
- temporal history: 6, 12, 24 periods;
- numeric/categorical mix;
- missingness;
- pandas chunked vs Arrow C-stream vs Parquet streaming;
- Rust CPU vs GPU only where both implement equivalent semantics;
- peak RSS and output size.

Candidate execution layers (DataFusion/Vortex/Lance) are accepted only after an end-to-end benchmark shows a material benefit on these workloads.
