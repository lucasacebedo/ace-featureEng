# Risk Feature Grammar

The alpha recognises semantic roles and proposes a bounded set of high-value feature families.

| Family | Examples |
|---|---|
| Utilisation | current balance / current limit; highest balance / limit |
| Repayment capacity | payment / balance; payment / payment due |
| Arrears burden | current arrears / balance; arrears positive flag |
| Behavioural recency | days since last payment buckets; time-since-event flags |
| Delinquency severity | worst status buckets; status-positive flags |
| Trend / window contrast | recent window vs longer window ratios and deltas |
| Payment reliability | reversal counts; broken-promise counts; count × recency |
| Exposure evolution | current / original balance; current minus average balance |
| Secured exposure | current balance / collateral proxy; LTV transformations |
| Segment-conditioned behaviour | segment × severity; segment × recency; segment × flag |
| Controlled composite | amount-bucket × flag × recency-bucket × segment, only when ACG accepts |
| Missingness | missing indicators for behaviourally meaningful fields |

The grammar is deliberately domain-bounded. It does not generate arbitrary polynomial powers or all pairwise arithmetic combinations.
