# Architecture — performance first

`ace-featureEng` is organized around one rule: avoid unnecessary work before making necessary work faster.

```text
Input adapter
    |
    +-- pandas/scikit
    +-- Arrow C stream
    +-- Parquet
    |
Semantic + temporal profiler (bounded sample)
    |
Candidate DAG / optional metadata-only semantic planner
    |
Measured compute planner
    |        \
    |         -> reject/choose faster plan before expensive work
    v
Discovery sample
    |
Quality/stability ranking
    |
Selected immutable feature recipe
    |
    +-- chunked pandas reference/compatibility path
    +-- Rust/Rayon dense path
    +-- Arrow columnar path
    +-- Parquet streaming path
    |
ace-varclus (optional next stage)
```

## Python layer

Python owns the sklearn contract, semantic orchestration, bounded discovery sampling, quality ranking and user-facing diagnostics. It should not own the large-data hot loop.

## Rust layer

Rust owns row/column feature kernels, fused temporal calculations, Arrow conversion, projected Parquet reads and streamed Parquet writes.

## Arrow boundary

`pyo3-arrow` imports Arrow-compatible objects through the Arrow PyCapsule interface. Original Arrow arrays are reused in Arrow output when possible; generated numeric features use contiguous Arrow `Float64Array`s.

## Temporal fusion

A temporal group is traversed once to derive multiple metrics. The engine does not create an independent dataframe traversal for each temporal statistic.

## Planning

The deterministic compute planner is authoritative for latency/memory safety. An optional semantic planner may reorder/deny search branches but cannot bypass the safety planner or execute arbitrary code.

## GPU

`wgpu` is retained for portable hardware discovery and future kernels. The current alpha does not route the mixed feature graph to GPU merely because a GPU exists. GPU execution becomes a default only after measured break-even + numerical parity on macOS/Metal and Windows/D3D12 or Vulkan.
