# API

## AceFeatureEngineer

```python
AceFeatureEngineer(
    backend="auto",
    max_features=None,
    keep_original=True,
    output="pandas",
)
```

### Key attributes after fit

- `roles_`: inferred semantic role per original feature;
- `feature_specs_`: generated feature plan and lineage;
- `generated_feature_names_`: output names;
- `backend_`: resolved backend;
- `device_`: GPU device name when discovered;
- `backend_reason_`: selection/fallback reason;
- `auto_config_`: resolved default hyperparameters.

### Diagnostics

```python
fe.feature_plan()
fe.diagnostics()
```
