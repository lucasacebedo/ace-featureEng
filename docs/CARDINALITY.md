# Cardinality and search breadth

Version `0.3.0a1` keeps quality ahead of search breadth.

Cardinality is no longer the primary optimization objective. **Feature quality comes first.** The library distinguishes:

1. **candidate width** — how many feature hypotheses are explored;
2. **state cardinality** — how many distinct states one categorical interaction can create;
3. **materialized width** — how many features survive to full-data execution.

## Discovery policy

Candidate width is allowed to grow on a bounded discovery sample. The engine then ranks/prunes before full materialization.

The state-cardinality guard is now a hard safety check rather than an early aggressive optimizer. Alpha defaults allow substantially more states than v0.1, while still rejecting combinations whose estimated support is too sparse.

For `n` rows:

```text
min_cell_rows = clamp(ceil(0.02% * n), 10, 250)
max_cardinality = clamp(max(128, n / min_cell_rows), 128, 4096)
```

These are alpha safety heuristics, not universal statistical optima.

## Why sample first

A potentially useful interaction should not be killed solely because materializing it on the full table would be expensive. The intended sequence is:

```text
expand on bounded sample
 -> measure quality/stability
 -> remove weak candidates
 -> compress redundancy
 -> materialize survivors on full data
```

This protects quality while preventing a full-data combinatorial explosion.

## Future gate

Observed-cardinality estimation, supervised rare-level consolidation and incremental complementarity will be added only after leakage-safe validation and benchmark coverage.
