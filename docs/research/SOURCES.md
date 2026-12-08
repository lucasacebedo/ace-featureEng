# Source register

Feature engineering / automated search:

- Max Kuhn and Kjell Johnson, *Feature Engineering and Selection*: https://feat.engineering/
- Featuretools Deep Feature Synthesis: https://docs.featuretools.com/en/stable/getting_started/afe.html
- tsfresh feature extraction/filtering: https://tsfresh.readthedocs.io/
- Lubba et al., catch22: https://doi.org/10.1007/s10618-019-00647-x
- Peng et al., minimum redundancy maximum relevance: https://pubmed.ncbi.nlm.nih.gov/16119262/
- OpenFE: https://arxiv.org/abs/2211.12507

Execution layer:

- Apache Arrow columnar format: https://arrow.apache.org/docs/format/Columnar.html
- Arrow Rust crates: https://arrow.apache.org/rust/
- Parquet Arrow reader/writer: https://docs.rs/parquet/latest/parquet/arrow/
- pyo3-arrow 0.21: https://docs.rs/pyo3-arrow/latest/pyo3_arrow/
- arro3: https://github.com/kylebarron/arro3

Candidate backends kept behind benchmark gates:

- DataFusion: https://datafusion.apache.org/
- Vortex: https://docs.vortex.dev/
- Lance format: https://lance.org/

The repository does not treat project-owned performance charts as evidence that ace-featureEng obtains the same acceleration. All ace-featureEng speed claims require repository-local reproducible benchmarks.
