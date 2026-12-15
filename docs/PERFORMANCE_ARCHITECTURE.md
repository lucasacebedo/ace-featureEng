# Performance architecture

Version: `0.4.0a1`.

## Principle

`ace-featureEng` optimizes **work avoided** before optimizing arithmetic. A feature search that reads every column, materializes every candidate and only then filters them is structurally slow regardless of language.

The alpha execution order is:

```text
schema/semantic micro-profile
    -> candidate DAG
    -> 2k-row measured calibration
    -> latency + peak-memory plan
    -> bounded discovery sample
    -> quality ranking
    -> selected feature recipe
    -> chunked pandas OR Arrow/Parquet native execution
```

## Data layer

### Arrow C interface

Arrow is the interchange boundary for the native fast path. Inputs exposing `__arrow_c_stream__` can cross into Rust without a pandas conversion. `pyo3-arrow` performs Arrow PyCapsule interchange and returns an `arro3.core.Table`.

### Parquet

Parquet is the default persistent format for the large-data path. The native reader:

- reads footer metadata before data;
- projects fitted input columns;
- decodes bounded `RecordBatch`es;
- executes columnar Rust kernels;
- writes output incrementally;
- flushes each batch as a row group to cap memory.

A temporary file is closed successfully before replacing the requested output path.

### Pandas

Pandas remains supported because it is a useful user-facing/scikit-learn object. Large pandas transforms are chunked so the library does not create an additional full dense input matrix.

## Why DataFusion, Vortex and Lance are not defaults yet

They are plausible optimization targets, not assumptions.

- DataFusion can add query optimization and streaming, but it also adds a substantial execution layer. It will be adopted only if an end-to-end benchmark shows a material benefit over the lower-level Arrow/Parquet implementation for our feature DAG.
- Vortex has promising scan/random-access benchmarks, but project benchmarks are not evidence of an ace-featureEng speedup.
- Lance is attractive for iterative ML/random access, but the same benchmark gate applies.

The library stays smaller until the extra layer proves value.

## Fused temporal execution

For one temporal series, mean, variance, slope, acceleration, momentum, RSI, range position, drawdown and recent-window statistics are derived in one pass. This is intentionally different from invoking one independent dataframe expression per metric.

## Cost estimation

### DataFrame preview

`preview(X, y)` performs semantic profiling on at most 8,192 rows and actual execution calibration on at most 2,048 rows. It estimates three policies: `fast`, `balanced`, `full`.

Memory planning includes the larger of:

- bounded discovery candidate matrix;
- full selected output for in-memory transforms;
- the transform chunk target.

### Parquet preview

`preview_parquet(path)` reads a small projected sample, executes the fitted recipe and performs an in-memory Parquet encode. The result is scaled with a safety factor. It includes projected input scan + compute + Parquet encoding, but explicitly does **not** pretend to know destination filesystem throughput.

## GPU policy

GPU support is an optional Cargo feature, not part of the standard wheel. Alpha.1 has no benchmark-approved GPU feature kernel, so the default build avoids the heavy GPU stack. A GPU-enabled build can probe hardware through `wgpu`, but `backend="gpu"` still falls back to Rust CPU until an equivalent GPU kernel beats CPU after transfer overhead and passes parity tests.

## Billion-scale execution

The 0.4 architecture adds **ACE State** and source-projection/zero-copy rules for
billion-scale research. See [Billion-scale architecture](BILLION_SCALE_ARCHITECTURE.md)
for the 1B x 500 benchmark contract, banking 50M x 24-month execution model,
mergeable sufficient state and the FeatureRank late-materialization design.

## Publication gate

No acceleration factor is published unless the benchmark records:

- equivalent feature semantics;
- same rows/columns and data types;
- output parity/tolerances;
- wall time over repeated runs;
- peak RSS;
- hardware and software versions;
- exact stage breakdown;
- raw benchmark result committed to the repository.
