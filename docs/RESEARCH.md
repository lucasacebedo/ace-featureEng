# Research basis

The design follows four principles from the feature-engineering literature:

1. feature engineering is a search over transformations, interactions, functional relationships and alternative representations;
2. that search itself can overfit, so it must live inside a sound validation framework;
3. categorical representation and rare-level treatment matter, especially for high-cardinality predictors;
4. feature generation should be followed by feature selection, not treated as an unlimited expansion step.

Additional design influences:

- automated feature synthesis motivates composable primitives, but this project replaces generic depth-first expansion with a risk-specific grammar and budgeted beam search;
- feature hashing motivates bounded representations for very large categorical spaces;
- ordered / out-of-fold target statistics motivate leakage-safe supervised scoring and future rare-level consolidation;
- recent credit-scoring work supports behavioural dimensions such as delinquency severity, utilisation, repayment behaviour and temporal change.

See `docs/research/SOURCES.md` for source links and notes.
