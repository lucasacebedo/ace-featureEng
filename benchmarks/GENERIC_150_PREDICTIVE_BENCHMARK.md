# Generic-150 predictive benchmark

This suite reuses the fixed list of 150 public OpenML classification datasets already stored in the repository.
It is an internal regression/quality benchmark, not a leaderboard submission.

The three pipelines are:

1. **RAW-XGB**: raw input -> common bounded tabular encoder -> default XGBoost.
2. **ACE FE-XGB**: ace-featureEng -> the same common encoder -> default XGBoost.
3. **ACE FE-VARCLUS-XGB**: ace-featureEng -> ace-varclus -> default XGBoost.

No L1 or other external feature selector is used. The train/test split and XGBoost
predictive hyperparameters are identical across the three branches. Only execution
parallelism is configured explicitly.

For categorical inputs in RAW-XGB and ACE FE-XGB the common encoder caps one-hot
cardinality at 256 categories per logical feature. ACE FE-VARCLUS-XGB uses the encoded
output of ace-varclus. Its training matrix is obtained through `fit_transform`, so
supervised categorical encoding is out-of-fold on training rows.

## Metrics

The suite stores AUC/Gini, KS, AUPRC, log loss, Brier score, accuracy, train-test
generalization gap, runtime and model width. It also measures:

- ACE generated feature count;
- business-semantic coverage and number of business recipes planned;
- VarClus selected features and compression ratio;
- delta Gini versus RAW-XGB;
- predictive value density = delta Gini / ACE generated feature count;
- encoded XGBoost input width relative to RAW-XGB.

For binary targets Gini is the standard `2*AUC - 1`. For multiclass targets the common
ranking field is `2*(macro one-vs-rest AUC)-1`; `aggregate_binary.csv` remains the
credit-scoring reference.

## Run on the Mac

```bash
cd /Users/lacebedo/ace-featureEng
git pull --ff-only

./benchmarks/run_generic_150_predictive_mac.sh --limit 3
```

If the smoke test succeeds, run all 150:

```bash
./benchmarks/run_generic_150_predictive_mac.sh
```

Results are written incrementally below `benchmarks/results/generic150_predictive_*`.
The important files are `results.csv`, `aggregate.csv`, `aggregate_binary.csv`,
`features.csv`, `system_info.json`, and `SUMMARY.md`.

To resume an interrupted run, reuse the exact output directory:

```bash
./benchmarks/run_generic_150_predictive_mac.sh \
  --output-dir benchmarks/results/generic150_predictive_YYYYMMDDTHHMMSSZ \
  --resume
```

`--resume` skips experiment/dataset pairs already completed successfully and retries
failed pairs. The full benchmark does not subsample rows; `--max-rows` exists only for
controlled smoke/performance diagnostics.
