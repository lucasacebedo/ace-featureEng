# Performance contract

The engineering target is **up to 1,000x acceleration on selected feature-search workloads** versus Python-heavy baselines. This is not a universal claim and is not published as achieved in alpha.1.

## How the design attacks latency

- prune before materialization;
- avoid full Cartesian interaction enumeration;
- fuse row-wise transforms in Rust;
- parallelise independent rows with Rayon;
- keep small workloads on CPU;
- use wgpu for large dense arithmetic where transfer cost is amortised;
- reuse encoded columns;
- bound output width automatically;
- connect directly to ace-varclus so redundant generated variables can be reduced immediately.

## Publication gate for any speedup claim

A speedup is reported only when:

1. baseline and candidate produce semantically equivalent features;
2. outputs pass numerical/cardinality parity checks;
3. machine, OS, CPU/GPU, package versions and wall times are recorded;
4. at least 5 warm runs are measured after one warm-up;
5. peak RSS is reported;
6. the benchmark script and raw JSON are committed.

For a 1,000x headline, the exact workload must be named. The project must never imply that every transformation or every dataset is 1,000x faster.
