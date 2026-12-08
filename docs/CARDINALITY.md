# ACE Cardinality Guard (ACG)

The cardinality controller is the core differentiator of the alpha.

## Problem

A naive interaction such as `amount × flag × recency × segment` can create millions of states. Most cells are then rare, unstable, expensive to materialize and prone to overfit.

## Procedure

For each candidate, ACG works before the full feature is created:

1. **Semantic compression.** Continuous monetary variables are treated as bounded candidate buckets for categorical crosses; flags are capped at 2 states; recency and tenure at 8 states; delinquency status at 6 states; segments at the adaptive global cap.
2. **Cardinality upper bound.** The product of effective input cardinalities is capped by the number of rows.
3. **Support gate.** A candidate is rejected when expected rows per cell fall below `min_cell_rows`.
4. **Adaptive budget.** `max_cardinality = min(256, floor(n / min_cell_rows))`, with `min_cell_rows = clamp(ceil(0.1% * n), 50, 1000)`.
5. **Cardinality pressure.** Deeper crosses are penalised even when they technically fit the budget.
6. **Best-first expansion.** Only high-priority parents are expanded; the engine never enumerates the complete Cartesian feature space.

The alpha uses a conservative analytical bound. The next release will add sampled observed-cardinality estimation and out-of-fold target-aware rare-level consolidation without changing the public default API.

## Design objective

ACG optimises three quantities simultaneously:

- predictive opportunity;
- minimum support / stability of each state;
- compute and memory cost.

It is intentionally stricter than a generic hashing trick because risk analytics typically requires interpretable and monitorable variables.
