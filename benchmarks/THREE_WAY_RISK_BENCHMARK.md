# Three-way risk feature-engineering benchmark

This benchmark compares three end-to-end binary-risk modelling pipelines on the public risk dataset registry in \`risk_datasets.py\`.

## Experiments

1. **Feature-engine -> L1 -> XGBoost**
   - \`DecisionTreeFeatures\` is used because Feature-engine has no single automatic feature-generation estimator.
   - Internal settings remain default except \`regression=False\` for binary classification and \`features_to_combine=1\` to prevent the documented default from enumerating every possible feature combination.
   - On very large datasets the feature generator is fitted on a stratified sample of 50k rows, then transformed over the full train/test data.
   - Original and generated features enter a shared L1 logistic selector.

2. **Featuretools -> L1 -> XGBoost**
   - Default \`featuretools.dfs\` feature synthesis.
   - \`n_jobs=1\` is the only execution change. Featuretools DFS on one dataframe does not gain a distributed scheduler.
   - Original and generated features enter the same shared L1 logistic selector.

3. **ace-featureEng -> ace-varclus -> XGBoost**
   - Default \`AceFeatureEngineer()\`.
   - Default \`VarClusACE()\`.
   - The variables selected by ace-varclus go directly into XGBoost.

All experiments use the same stratified 75/25 split and random seed. XGBoost predictive hyperparameters are defaults; \`n_jobs\` and \`random_state\` are set only for compute utilisation and reproducibility.

## L1 selector

For the two competitor feature-generation pipelines, categorical variables are one-hot encoded and numeric variables are median-imputed and standardized. Logistic regression with L1 penalty selects non-zero coefficients. The selector fit is capped at a stratified 100k rows by default for predictable runtime, while XGBoost is fitted on the full training set using the selected columns.

## Metrics

Per experiment and dataset:

- generated features;
- encoded/model-input features;
- selected features and compression ratio;
- train/test ROC AUC and Gini;
- train/test KS;
- train/test AUPRC;
- train/test log-loss and Brier score;
- Gini and AUPRC generalization gaps;
- generator, selector, XGBoost and total wall time;
- selected feature names.

The aggregate report ranks pipelines by dataset-level test Gini and reports wins, mean rank, median/mean Gini, lower-quartile Gini, median KS/AUPRC, generalization gap, model width and runtime.

## Run

~~~bash
./benchmarks/run_three_way_risk_benchmark_mac.sh
~~~

Quick smoke test:

~~~bash
./benchmarks/run_three_way_risk_benchmark_mac.sh --datasets german_credit,credit_approval,taiwan_default
~~~

Outputs are written incrementally to \`benchmarks/results/three_way_<timestamp>/\`:
\`results.csv\`, \`results.json\`, \`aggregate.csv\`, \`selected_features.csv\`, \`system_info.json\`, and \`SUMMARY.md\`.


## Featuretools compatibility isolation

Featuretools 1.31.0 and Woodwork 0.31.0 were released with Python 3.12 support.
The comparison runner therefore keeps the main benchmark on the project's current
Python while running only Featuretools feature synthesis in an isolated
`.venv-featuretools312` environment with Python 3.12 and pandas 2.2.3.

The runner uses `uv` to install/manage Python 3.12 automatically; Homebrew is
not required for this Python environment. Train/test frames are exchanged with
the worker through temporary CSV files. Feature definitions are fitted on
train only and then applied to test.


## Stable Featuretools execution policy

Featuretools is intentionally executed with `n_jobs=1` inside the isolated
Python 3.12 worker. The benchmark uses a single dataframe, for which
Featuretools reduces DFS depth to 1; enabling Dask adds an optional distributed
runtime and dependency surface without changing the feature definitions.

The rest of the benchmark continues to use all available Apple Silicon CPU
threads for ACE, linear selection, BLAS/OpenMP and XGBoost. This policy favors
reproducibility and benchmark completion over unnecessary Featuretools
scheduler overhead.
