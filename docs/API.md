# API — 0.3.0a1

## AceFeatureEngineer

```python
AceFeatureEngineer(
    backend="auto",
    effort="auto",
    max_wait_seconds=30.0,
    max_memory_mb=1024.0,
    max_features=None,
    keep_original=True,
    output="pandas",
    quality_filter=True,
    planner="deterministic",
    planner_callback=None,
    random_state=42,
)
```

The recommended call is still simply:

```python
AceFeatureEngineer()
```

### backend

- `auto`: choose the measured safe native path;
- `rust`: prefer native Rust CPU;
- `gpu`: prefer GPU capability but fall back to Rust CPU when unsupported/slower;
- `python`: reference implementation.

GPU preference never means fail without a GPU.

### effort

- `auto`: richest plan fitting time + memory budget;
- `fast`: 128 candidate cap, 64 output cap, 4 raw temporal groups, 4,096 discovery rows;
- `balanced`: 384 / 192 / 12 / 12,000;
- `full`: 768 / 384 / 64 / 32,000.

Explicit effort may exceed the time budget because the caller selected quality deliberately. Memory stays a hard safety boundary.

## Preflight

```python
preview = fe.preview(X_train, y_train)
print(preview)
print(preview.as_dict())
```

The preview executes only a micro-calibration (<=2,048 rows) after bounded semantic profiling.

## Fit / transform

```python
fe.fit(X_train, y_train)
X_fe = fe.transform(X_test)
```

Large pandas transforms are internally chunked.

## Arrow fast path

```python
arrow_table = fe.transform_arrow(table)
```

The input must expose the Arrow C stream interface. The native output is an `arro3.core.Table`.

## Parquet fast path

```python
info = fe.parquet_info("data.parquet")
cheap = fe.estimate_parquet("data.parquet")
scan_aware = fe.preview_parquet("data.parquet")
stats = fe.transform_parquet("data.parquet", "features.parquet")
```

`preview_parquet()` calibrates a projected sample and includes input scan, feature compute and Parquet encoding. It explicitly does not claim to know destination filesystem throughput.

## Diagnostics

After fit:

```python
fe.generated_feature_names_
fe.feature_specs_
fe.temporal_groups_
fe.feature_quality_
fe.execution_preview_
fe.backend_
fe.device_
fe.backend_reason_
fe.feature_plan()
fe.diagnostics()
fe.estimate_transform(rows=1_000_000)
```

## Hybrid semantic planner

```python
def planner(metadata):
    return {
        "prioritize_families": ["temporal_series", "business_ratio"],
        "prioritize_series": ["balance", "payment"],
        "max_depth": 3,
    }

fe = AceFeatureEngineer(planner="hybrid", planner_callback=planner)
```

The planner receives metadata only and returns a validated directive, never executable code.
