# Planning architecture

The library separates two planning problems.

## Compute planner — deterministic

The compute planner decides how much work is safe and which available execution path to use. It uses measured calibration and resource constraints, not an LLM.

Inputs include:

- row/column counts;
- number of candidates;
- temporal groups;
- measured calibration throughput;
- time budget;
- memory budget;
- native/GPU availability;
- output mode.

It resolves `fast`, `balanced`, or `full` effort and stops before expensive work when no safe plan fits.

## Feature planner — optional semantic AI

`planner="deterministic"` is the default.

`planner="hybrid"` accepts a caller-provided `planner_callback`. The callback receives metadata only:

```json
{
  "task": "supervised",
  "rows": 1000000,
  "columns": 180,
  "semantic_counts": {"balance": 12, "payment": 12, "segment": 3},
  "temporal_series": [{"name": "balance", "points": 12}],
  "available_families": ["business_ratio", "temporal_series", "temporal_window"],
  "feature_budget": 192,
  "max_depth": 4
}
```

Raw observations are not included.

The callback may return only the closed directive:

```json
{
  "prioritize_families": ["business_ratio", "temporal_series"],
  "deprioritize_families": ["shape"],
  "deny_families": [],
  "prioritize_series": ["payment", "balance"],
  "deny_series": [],
  "max_depth": 3
}
```

Unknown feature families, unknown temporal-series names, invalid depth and non-mapping responses are rejected.

The feature planner can reduce search space. It cannot execute code, bypass validation, change backend safety or invent an operator.
