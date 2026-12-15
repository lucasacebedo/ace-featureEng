# Billion-scale architecture: ACE State + FeatureRank

Version target: `0.4.0a1`.

## Objective

The scale target is not a large in-memory dataframe. It is a banking workload:

- up to 50 million customers;
- 24 or more months of history;
- 500+ source variables;
- approximately 1.2 billion customer-month rows;
- repeated feature discovery and model experimentation.

A hypothetical `1,000,000,000 x 500` dense float64 matrix contains 500 billion
cells and is about 4 TB before dataframe/index/object overhead. Reading 4 TB in
10 seconds requires 400 GB/s of sustained aggregate input bandwidth before any
feature computation. No single-process algorithm can make that physical I/O
disappear.

The architecture therefore treats **work avoided** as the primary optimization.
The goal is seconds-level experimentation without repeatedly scanning or copying
the complete historical dataset.

## Non-negotiable invariants

1. Never materialize the billion-row target matrix just to benchmark it.
2. Never create a full converted copy of the source before feature execution.
3. Preserve source buffers whenever they already expose Arrow/native numeric memory.
4. Push source-column projection down before decode.
5. Process bounded batches and release them immediately.
6. Maintain mergeable sufficient state so repeated experiments do not rescan history.
7. Materialize only candidate features that survive discovery/ranking.
8. Keep exact full-data execution available, but report when it is I/O-bound.
9. A GPU is optional. CPU fallback must always work.
10. Predictive-quality gates use real datasets; systems throughput alone cannot approve a release.

## The key idea: ACE State

Traditional feature engineering repeatedly executes:

```text
raw history
  -> dataframe conversion
  -> candidate feature 1
  -> candidate feature 2
  -> ...
  -> discard most candidates
```

ACE State reverses the order:

```text
raw / database / object store / stream
      |
      | one projected streaming pass
      v
mergeable sufficient states
      |
      +----> discovery / ranking / pruning
      |          (small state only)
      v
final feature recipe
      |
      | late materialization
      v
selected production features
```

A batch is summarized independently. States are associative:

```text
S(A union B) = merge(S(A), S(B))
```

This means partitions can be processed in parallel, monthly states can be updated
incrementally, and a historical backfill does not have to be repeated when a
researcher changes the candidate graph.

The first native state contains, per numeric input:

- observed count;
- missing count;
- nonzero count;
- sum;
- sum of squares;
- minimum;
- maximum.

These are sufficient for many screening and normalization decisions. The state
contract will grow with mergeable supervised histograms, quantile sketches and
temporal state, but it must remain bounded by variables/bins, never by rows.

## FeatureRank: PageRank-style candidate prioritization

The PageRank analogy is architectural, not literal. Search engines do not rank the
web from raw pages at query time; they maintain compact graph state and answer a
query from that state. ACE should not rediscover features by rescanning a billion
rows on every experiment.

Candidate recipes form a directed graph. Source variables are roots; derived
features are nodes; dependencies are edges. A bounded iterative ranking can use:

```text
score_i =
    alpha * predictive_evidence_i
  + beta  * parent_signal_i
  + eta   * complementarity_i
  + kappa * stability_i
  - gamma * compute_cost_i
  - delta * redundancy_i
  - rho   * source_io_cost_i
```

The important term at billion scale is `source_io_cost`: a candidate that needs
40 extra columns should be penalized before those columns are decoded. Only the
top frontier is evaluated exactly OOF on a bounded representative sample. Only
the final recipe is executed on the full stream.

This creates a two-level search:

1. **State search** -- millions of candidate hypotheses can be scored/pruned from
   sketches and a small OOF sample.
2. **Late materialization** -- tens/hundreds of final features touch the full
   projected stream.

## Zero-copy execution boundary

Arrow's C data/stream interfaces are the native interchange boundary. The engine
does not require the source to be Parquet.

Any system that can yield Arrow-compatible batches can be an input adapter:

- Parquet / Arrow IPC;
- database query engines;
- lakehouse readers;
- object-store scanners;
- pandas/Polars/other dataframe engines through Arrow interchange;
- application streams.

The native Arrow executor now borrows supported numeric buffers directly for
Float32/64, signed/unsigned integers and booleans. Strings/dictionaries retain a
bounded conversion fallback because hashing/normalization creates new numeric
values.

When `keep_original=False`, the fitted recipe is remapped onto only the source
columns that surviving features actually require. Parquet projection pushdown
therefore avoids decoding unused columns entirely.

## Banking temporal mode

For 50M customers x 24 months, a wide pivot is the wrong execution model.

Preferred source layout:

```text
customer_id | month | v1 | ... | v500
```

If partitions are ordered by customer and month, a temporal worker keeps only the
current customer's rolling state, emits the selected customer-level features and
drops the monthly observations. If partitions are not globally ordered, states
are produced per partition and merged by customer key.

The long-run target is:

```text
monthly batch
  -> update ACE State
  -> merge with previous state
  -> update only affected features
```

A new month should cost roughly one month of input, not a rescan of 24 months.

## Billion benchmark contract

`benchmarks/billion_scale_autosearch.py` never allocates 1B x 500. It:

1. verifies the calibration allocation before creating it;
2. measures a bounded 500-column sample;
3. measures the mergeable-state scan rate;
4. explores batch sizes and keeps the best measured configuration;
5. records the experiment ratchet;
6. extrapolates the physical cost of:
   - a full 1B x 500 cold scan;
   - a projected scan of only required source columns;
   - selected feature computation;
   - 50M customers x 24 months;
7. reports the bandwidth required to hit the seconds-level target.

An extrapolation is always labelled as an extrapolation. A target result is never
reported as measured unless those rows were actually processed.

## Autoresearch ratchet

The performance agent follows a fixed objective rather than subjective tuning.

Primary systems objective:

```text
minimize projected_pipeline_seconds
subject to:
  target materialized == false
  no full source copy
  bounded peak memory
  output parity
  real-data quality gates do not regress
```

Quality gates:

- OpenML real classification suite;
- risk datasets;
- ace-varclus OOF AUC/Gini/IV/stability;
- no silent native fallback.

Every experiment records:

- commit;
- hardware/software environment;
- sample rows/columns;
- required input columns;
- batch size;
- rows/s and cells/s;
- projected 1B x 500 time;
- peak memory when available;
- quality summary.

A change is retained only when it improves the primary objective without violating
a quality or correctness gate.

## What "10x" means

The project may use **10x faster** as a target, but it is never a release claim
without a like-for-like benchmark. The comparison must include equivalent work,
same source data, same validation semantics, same hardware and the complete
end-to-end stage being compared.

For a cold full scan, the lower bound is storage/memory bandwidth. For repeated
experimentation, ACE State is designed to change the problem itself so that the
raw 4-5 TB history is not the object repeatedly processed.
