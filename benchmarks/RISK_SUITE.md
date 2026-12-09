# Risk Analytics benchmark suite

This suite benchmarks the **default** `AceFeatureEngineer()` configuration on public credit/risk datasets and then runs the default `VarClusACE()` selector on the resulting feature matrix.

It measures per dataset:

1. **speed** — fit and transform wall time for ace-featureEng and ace-varclus;
2. **feature volume** — raw variables, variables generated, and variables retained after VarClus;
3. **out-of-sample variable quality** — absolute univariate Gini and KS on a stratified holdout;
4. **multivariate parsimony** — residual-forward logistic selection on the numeric VarClus output, recording model Gini/AUPRC and the minimum predictors needed to reach 95%/99% of best observed Gini;
5. **low-Gini synergy** — variables with individual Gini below 0.05 that still add at least 0.005 Gini conditionally.

Dataset download time and the separate post-hoc quality-scoring pass are excluded from library timing.

## Dataset registry

The run includes 12 public OpenML datasets so at least 10 can complete even if a remote dataset is temporarily unavailable:

- German Credit — OpenML 31
- Credit Approval — OpenML 29
- Default of Credit Card Clients — OpenML 42477
- Give Me Some Credit — OpenML 43978
- Credit Risk Dataset — OpenML 43454
- Home Credit Default Risk main table — OpenML 45567
- Home Equity Line of Credit — OpenML 45026
- Polish Companies Bankruptcy 5-year — OpenML 42987
- Vehicle Loan Default Prediction — OpenML 46430
- German Credit expanded representation — OpenML 46421
- Bank Customer Churn — OpenML 43390
- Australian Credit Approval — OpenML 40509
- Credit Card Fraud Detection — OpenML 42175
- Fraud Detection Updated — OpenML 46359
- Bank Account Fraud - base — OpenML 46646
- Bank Account Fraud - variant III — OpenML 46796
- Bank Account Fraud - variant IV — OpenML 46644

## Run on Apple Silicon

From the ace-featureEng repository root:

~~~bash
chmod +x benchmarks/run_risk_suite_mac.sh
./benchmarks/run_risk_suite_mac.sh
~~~

The runner creates an isolated virtual environment, enables all logical CPU threads for Rayon/BLAS/Accelerate, sets `RUSTFLAGS=-C target-cpu=native`, uses the local ace-featureEng checkout, and uses a sibling `../ace-varclus` checkout when available. If ace-varclus is missing it clones the public repository.

Datasets run sequentially. This intentionally avoids running multiple memory-heavy datasets at the same time on a 16 GB machine while allowing each native kernel to consume the available CPU threads.

The current ace-featureEng default execution path is Rust CPU. GPU probing is not compiled into the standard wheel because the alpha does not yet have a benchmark-approved GPU feature kernel. Enabling GPU detection alone would not accelerate this suite.

## Outputs

Each run creates `benchmarks/results/<timestamp>/`:

- `datasets.csv` — dataset-level counts, times, backends, Gini/KS summaries and status;
- `datasets.json` — the same dataset-level results in JSON;
- `variables.csv` — variable-level Gini/KS for raw, generated and VarClus-selected stages;
- `system_info.json` — CPU, RAM, Python and thread configuration;
- `SUMMARY.md` — compact report.

The process exits non-zero if fewer than 10 datasets finish successfully.

## Quality methodology

A single stratified train/test split (75/25, seed 42) is used. All target-aware feature discovery and VarClus fitting happen on train only.

For each variable on holdout test:

- numeric variables use their test values after train-median imputation;
- categorical variables use a smoothed target-rate mapping learned on train;
- Gini = `abs(2*AUC - 1)`;
- KS = maximum absolute separation between TPR and FPR.

For speed, quality evaluation is capped at 100k train rows and 50k test rows. **ace-featureEng and ace-varclus still run on the full train/test dataset.**

## Subsets

~~~bash
./benchmarks/run_risk_suite_mac.sh --datasets german_credit,taiwan_default,heloc
~~~

Custom output directory:

~~~bash
./benchmarks/run_risk_suite_mac.sh --output-dir ~/Desktop/ace-risk-benchmark
~~~

Native Rust is required by default. `--allow-python-fallback` is available only for debugging.


## Parsimony and conditional signal

The suite does not assume that the strongest univariate variables form the best multivariate subset. After VarClus, the numeric selected matrix is ordered with a residual-forward procedure. At each step a regularized logistic model is fitted on train, residuals are computed, and the remaining predictor with the strongest residual relationship is added. Holdout labels are never used to choose the next variable.

The output records model Gini and AUPRC at every step, the smallest number of predictors reaching 95% and 99% of the best observed Gini, and flags low-univariate-Gini predictors that still make a material conditional contribution. These rows are stored in variables.csv with stage conditional_forward.


### Non-linear interaction check

A second diagnostic fits an ExtraTrees model on the numeric VarClus output. Each
selected predictor is then permuted on holdout while every other predictor stays
unchanged. The resulting drop in holdout Gini is a conditional importance
measure that can capture non-linear interactions. A predictor is flagged as a
low-Gini synergy variable when its individual Gini is below 0.05 but permuting
it reduces model Gini by at least 0.005.

The suite also ranks predictors by tree importance and refits sparse ExtraTrees
models at 1, 2, 4, 8, 12, 16, 24, 32 and full width. This gives a second,
non-linear estimate of the minimum predictor count needed to preserve 95% or
99% of model Gini.
