# ace-featureEng

`ace-featureEng` is a risk-first automatic feature-engineering library with a Rust core. It is built for behavioural credit-risk and collections-style data where useful predictors often live in ratios, recency, delinquency severity, payment behaviour, exposure evolution, flags, segments and controlled interactions.

The first alpha is **not** a generic mathematical feature factory. Its differentiator is a semantic feature grammar plus cardinality-aware search that can explore constructs such as:

```text
amount × flag × recency × segment
balance / limit
payment / balance
payment / payment_due
arrears / balance
recency × delinquency_status
segment × delinquency_status
count × recency
```

without materialising the full Cartesian search space.

## Minimal use

```python
from ace_feature_eng import AceFeatureEngineer

fe = AceFeatureEngineer()
X_train_fe = fe.fit_transform(X_train, y_train)
X_test_fe = fe.transform(X_test)

print(fe.diagnostics())
print(fe.feature_plan().head(20))
```

The normal default is `backend="auto"`. GPU is a preference, never a hard requirement. If no suitable hardware adapter exists, or GPU execution fails, the library falls back to Rust CPU and then to the Python reference path rather than failing the experiment.

## Native composition with ace-varclus

```python
from sklearn.linear_model import LogisticRegression
from ace_feature_eng import make_risk_pipeline

model = make_risk_pipeline(LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
```

Pipeline:

```text
raw data -> ace-featureEng -> ace-varclus -> model
```

For a source checkout of the sibling library:

```bash
pip install git+https://github.com/lucasacebedo/ace-varclus.git
```

## What the default alpha does

| Problem | Default behaviour |
|---|---|
| Mixed numeric/categorical input | Automatic semantic role inference |
| Monetary / exposure variables | Signed-log, flags, ratios and deltas |
| Recency / tenure | Bounded recency buckets and interactions |
| Delinquency status | Severity buckets and controlled crosses |
| Segments / flags | Cardinality-gated interactions |
| Missing values | Explicit missingness signals; safe arithmetic |
| Division by zero | Returns missing, never crashes |
| Interaction explosion | ACE Cardinality Guard rejects sparse crosses before materialisation |
| Search depth | Bounded to 4, best-first rather than exhaustive |
| Output width | Automatic feature budget, max 512 in alpha |
| CPU | Rayon-parallel Rust core |
| GPU | wgpu portability across Metal / Direct3D 12 / Vulkan; resilient fallback |
| Downstream redundancy | Native sklearn composition with `VarClusACE()` |

## Cardinality-aware search

For each categorical or bucketed interaction, the engine estimates effective cardinality and expected observations per state before creating the feature. The default adaptive budget is:

```text
min_cell_rows = clamp(ceil(0.1% * n), 50, 1000)
max_cardinality = min(256, floor(n / min_cell_rows))
```

Deeper crosses receive extra cardinality pressure. This makes four-way risk composites possible when the data support them and rejects them when they would mostly create rare cells.

See [ACE Cardinality Guard](docs/CARDINALITY.md) and [Risk Feature Grammar](docs/RISK_FEATURE_GRAMMAR.md).

## Performance position

The design goal is to make feature search interactive at 100k+ rows and to target **up to 1,000x** improvement on selected workloads where Python-heavy baselines perform repeated enumeration/materialisation. Alpha.1 does **not** claim a universal 1,000x speedup. Any published speedup must pass the benchmark publication gate in [Performance](docs/PERFORMANCE.md).

The speed strategy is primarily algorithmic first, native second:

- prune candidates before materialisation;
- bounded semantic grammar instead of arbitrary Cartesian search;
- Rust row kernels and Rayon parallelism;
- GPU only beyond a workload break-even point;
- immediate handoff to ace-varclus for redundancy reduction.

## Research basis

The project is informed by the modern feature-engineering framework of transformations, categorical representation, interactions, profile/time-based summaries, missingness handling, and subsequent feature selection. It also incorporates ideas from automated feature synthesis, feature hashing and leakage-safe target-statistic research, adapted to a risk-specific and stability-aware search procedure.

See [Research](docs/RESEARCH.md) and [Source register](docs/research/SOURCES.md).

## Development

```bash
python -m pip install -e ".[dev]"
pytest -q
python scripts/audit_repo.py
python scripts/debug_repo.py
python scripts/approve_release.py
```

Native build:

```bash
maturin develop --release
```

## Release quality gate

Three executable reviewers are included:

1. `scripts/audit_repo.py` — architecture, dependencies, docs and claim discipline;
2. `scripts/debug_repo.py` — Python tests, bytecode checks, Rust fmt/clippy/tests;
3. `scripts/approve_release.py` — final pass/fail gate after the first two succeed.

CI runs the stack on Linux, macOS and Windows.

## Alpha boundaries

- Alpha.1 uses analytical cardinality estimation; sampled observed-cardinality and OOF target-aware level consolidation are planned next.
- The GPU kernel infrastructure is present, but mixed-grammar execution defaults to Rust CPU until dense GPU dispatch is benchmarked and validated.
- Rust/native builds require a Rust toolchain; source checkout without the extension uses the Python reference implementation.
- Target-aware candidate scoring, temporal/group-safe cross-fitting, PSI/PRS stability gates and monotonic WOE consolidation are roadmap items rather than silently claimed features.

## License

MIT.
