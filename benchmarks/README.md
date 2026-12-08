# Benchmarks

`ace-featureEng` has a **1,000x performance target**, not a 1,000x published claim.
No speedup is stated unless a reproducible benchmark demonstrates it on the same
feature grammar, same input, same output semantics, and same hardware.

Primary regression shape:

```bash
python benchmarks/benchmark_risk_features.py --rows 100000 --backend auto
```

Release benchmarks must record wall time, generated feature count, peak memory,
backend/device, hardware, software versions, and numerical parity. Comparisons with
other libraries must use semantically equivalent operations rather than comparing a
single vectorized ratio against a general search engine.
