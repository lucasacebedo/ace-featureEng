# Risk Feature Grammar

The engine recognises semantic roles and proposes a bounded set of feature families. Anonymous numeric columns receive only signed-log shape and a missingness flag.

| Family | What is actually planned |
|---|---|
| Business ratios | Whitelisted pairs such as utilisation, payment coverage, arrears burden, remaining balance or principal, loan-to-value, debit/credit mix and cash-advance share |
| Business events | First-payment default when a delinquency status and account tenure are both present |
| Business windows | L3M, L6M and L12M aggregates on recognized monthly series: mean, sum, min, max, nonzero count, or delinquency counts, depending on the concept |
| Window ratios | Sum-ratio of aligned monthly series, including current balance or arrears over its own recent average |
| Temporal series | Thirteen fused metrics per monthly group: mean, volatility, slope, minimum, maximum, nonzero count, range position, momentum, current-to-mean ratio, recent-versus-previous ratio, acceleration, RSI and normalized maximum drawdown |
| Temporal windows | Recent/long and recent/previous ratio and delta for aggregate columns such as `payment_L3M` |
| Shape | Signed log1p for amount, balance, arrears and generic numeric columns |
| Missingness | Missing flag for amount, balance, payment, arrears, count, status, recency and generic numeric columns |
| Flags | Positive flag for amount-like fields, counts and status |
| Recency | Log bucket for recency and tenure |
| Delinquency | Severity bucket for status |
| Controlled cross | Hashed cross of high-priority categorical or recency pairs when the cardinality guard accepts it |
| Amount × flag | Product of a flag and an amount-like column |

The grammar does not generate polynomial powers, arbitrary numeric pairs, or four-way composites. The Python reference also emits a missing flag for `limit` and `payment_due`.
