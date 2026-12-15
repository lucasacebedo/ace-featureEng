# Billion-scale execution contract

## Objective

The scale target is a logical 1,000,000,000 rows x 500 columns workload
(500 billion cells), motivated by banking histories such as 50 million
customers x 24 monthly observations with hundreds of source variables.

The objective is not to create a 4 TB float64 copy and then process it. That is
the anti-pattern this engine explicitly forbids.

## Physical constraint

A dense 1B x 500 float64 matrix is approximately 4 TB before container,
filesystem, index, validity bitmap, compression or output overhead. On a
single host, an algorithm that must read every byte cannot complete in a few
seconds unless the storage and memory subsystem can physically deliver
terabytes per second.

Therefore ACE optimises bytes that never need to be read, copied or
materialised, not only arithmetic throughput.

## ACE Sparse FeatureGraph

A fitted recipe is compiled into a dependency graph.

1. Discovery is performed on a bounded representative sample.
2. Only evidence-backed generated features survive.
3. The dependency closure of those survivors is computed.
4. Columnar sources are projection-pushed to that closure.
5. Numeric, boolean and standard UTF-8 Arrow buffers are borrowed directly.
6. Generated features are computed in Rust in bounded record batches.
7. Outputs can be streamed immediately to a downstream consumer.
8. The original source is never rewritten or duplicated.

This means effective work is proportional to the surviving dependency graph,
not automatically to rows x all source columns.

## Format-agnostic boundary

The execution boundary is the Arrow C Stream interface. A data source can be
Parquet, Arrow IPC, a database connector, Polars, PyArrow, DuckDB, a custom
reader, or another system as long as it can expose bounded Arrow record
batches.

Source-specific adapters are responsible only for projection/filter pushdown.
The feature kernels are source-format agnostic.

transform_stream() consumes and releases one Arrow-compatible chunk at a time.
It does not concatenate the source.

## Zero-copy policy

For supported Arrow primitive types, Rust reads the source Arrow buffers in
place. There is no Vec<f64> staging copy.

Current direct views:

- float64 / float32;
- signed and unsigned 8/16/32/64-bit integers;
- boolean;
- UTF-8 and large UTF-8 strings (stable hash computed directly).

Unsupported or encoded Arrow types use a compatibility fallback. Diagnostics
must make any fallback visible.

Generated outputs necessarily require memory, but only for the current batch.
Temporal selected outputs are moved into Arrow arrays rather than cloned.

## Autosearch loop

benchmarks/billion_scale_autosearch.py implements the scale-search loop:

1. use a real OpenML dataset (MNIST 784, dataset 554) with 500 real numeric
   columns;
2. fit candidate feature plans on a bounded training sample;
3. measure predictive AUC;
4. run Rust batch-size probes on real Arrow buffers;
5. extrapolate the 1B-row target;
6. execute the full logical 1B target only when the calibrated estimate is
   below the execution gate;
7. retain the best plan under the latency constraint.

The search optimises measured evidence, not hard-coded assumptions.

## Benchmark metrics

Every scale result records:

- physical source rows and columns;
- logical target rows, columns and cells;
- generated feature count;
- required source-column count;
- zero-copy ratio;
- best record-batch size;
- rows/second;
- effective target cells/second;
- projected bytes avoided by dependency projection;
- estimated target latency;
- measured target latency when the execution gate is met;
- validation AUC for the selected feature plan.

## Quality constraints

Speed is not accepted by dropping predictive signal. A candidate is only an
improvement when it satisfies the predictive-quality gate and does not create
data leakage.

ace-varclus remains the downstream selector/encoder and is independently
validated against real OpenML classification datasets and fastbinning.

## Banking long-history path

For long-format banking histories, the next execution layer is a sorted
entity-time reducer:

source -> projected Arrow batches -> customer/time reducer -> generated
customer state -> selector/model

When data are sorted or partitioned by customer, only the current customer's
rolling state needs to be live. The 24-month raw history does not need to be
pivoted into a massive intermediate wide table.

The design target is bounded memory in the size of the active batch or active
entity state, not in the total source size.
