# Business-relevance feature engineering

ACE feature engineering should create variables because they encode a defensible
relationship, not merely because two numeric columns can be combined.

A review of a detailed credit-behaviour calculation catalogue showed that a
large collection of named calculations collapses into a small number of
reusable patterns:

- recency and tenure from dates;
- rolling averages;
- rolling minimum/maximum or best/worst states;
- event and activity counts over recent windows;
- economically meaningful ratios such as utilisation, payment coverage,
  arrears burden, remaining balance/principal, loan-to-value and debit/credit mix;
- a small number of conditional event flags.

The implementation therefore uses a **business relevance gate** before expensive
feature materialisation.

## Principles

1. **Semantic concept first.** A column is mapped conservatively to a concept
   such as current balance, limit, payment, amount due, arrears, collateral,
   original amount, outstanding principal, debit, credit or cash advance.

2. **Relationship whitelist.** Multi-column arithmetic is generated only for
   concept pairs with a clear economic interpretation. Arbitrary numeric ×
   numeric ratios/products/differences are not part of the default grammar.

3. **Canonical representation.** Reciprocal or equivalent relationships are
   not emitted together by default. For example, debt / asset value is preferred
   as a loan-to-value style representation rather than materialising both it and
   its reciprocal.

4. **Temporal affinity.** If the inputs are explicitly lagged/windowed columns,
   only matching periods are paired rather than creating all lag cross-products.

5. **Statistical validation comes second.** Business relevance determines which
   candidates deserve to exist; supervised quality scoring then decides which
   of those candidates survive.

6. **Bounded complexity.** Candidate count grows with recognized semantic
   concepts, not with the square of all numeric columns.

## Default canonical relationships

The registry covers:

- current balance / credit limit;
- payment / statement balance;
- payment / current balance;
- payment / payment due;
- arrears / current balance;
- current balance / original amount;
- outstanding principal / original amount;
- current balance / current or generic asset value;
- original amount / original or generic asset value;
- maximum balance / credit limit;
- minimum balance / credit limit;
- debits / credits;
- cash advance / credit limit;
- cash advance / debits;
- broken promises / promises made.

A delinquency status paired with account tenure can also emit a first-payment-default flag. Recognized monthly series can emit bounded L3M, L6M and L12M aggregates and sum-ratios.

The registry is deliberately small. New relationships should be added only when
there is a reusable business rationale and an accompanying test.

## Diagnostics

A fitted `AceFeatureEngineer` stores `business_semantics_` with:

- column count, recognized-column count and coverage;
- `concept_counts`;
- `columns_by_concept`, mapping each recognized column to its concept;
- the number of planned business features, window features, covered temporal series and relation labels.

This makes generated features auditable and gives an explicit signal when a
dataset has anonymous columns and business semantics cannot be inferred safely.
