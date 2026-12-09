# ACE four-pipeline ablation benchmark

This experiment isolates the incremental value of feature generation and variable selection.

## Pipelines

1. **raw -> XGBoost**
   - Raw input.
   - Shared benchmark encoder for numeric/categorical data.
   - Default XGBoost predictive hyperparameters.

2. **ace-featureEng -> XGBoost**
   - Default ace-featureEng feature discovery.
   - Original and generated features.
   - Same shared benchmark encoder.
   - Default XGBoost.

3. **ace-featureEng -> L1 -> XGBoost**
   - Uses the exact same ace-featureEng output as pipeline 2.
   - L1 logistic selection on the encoded feature matrix.
   - Default XGBoost.

4. **ace-featureEng -> ace-varclus -> XGBoost**
   - Uses the exact same ace-featureEng output as pipelines 2 and 3.
   - ace-varclus performs structural clustering and representative selection.
   - Default XGBoost.

## Attribution

- **ACE FE gain vs raw** = value created by automatic feature engineering.
- **L1 delta vs ACE FE** = value or loss from a predictive sparse selector.
- **VarClus delta vs ACE FE** = value or loss from structural variable clustering.
- **VarClus delta vs L1** = whether structural selection is competitive with a predictive selector on the same ACE candidates.

## Outputs

Each run writes to `benchmarks/results/ace_ablation_<timestamp>/`:

- `results.csv`
- `results.json`
- `aggregate.csv`
- `varclus_value.csv`
- `selected_features.csv`
- `system_info.json`
- `SUMMARY.md`

The dedicated `varclus_value.csv` includes Gini deltas, Gini retention, feature reduction, model width and runtime ratios.

## Reproducibility

All four pipelines use the same stratified 75/25 split with seed 42 by default.
The three ACE branches share one fitted ace-featureEng transformation per dataset, so selector comparisons are made against an identical feature candidate set.

Run all public risk datasets on macOS:

~~~bash
./benchmarks/run_ace_ablation_mac.sh
~~~

Run a focused subset:

~~~bash
./benchmarks/run_ace_ablation_mac.sh \
  --datasets german_credit,home_credit_main,baf_variant_iii
~~~

Force full ACE discovery for a quality sensitivity run:

~~~bash
./benchmarks/run_ace_ablation_mac.sh --ace-effort full
~~~
