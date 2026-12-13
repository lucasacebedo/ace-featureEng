//! Pipeline de riesgo crediticio sobre solicitantes sintéticos.
//! Etapas: ingerir, partir, crear variables, entrenar, evaluar, conservar o descartar.

use std::fs;
use std::path::Path;

use crate::research::{check_rounds, keep_winner_loop, render_tsv, Outcome};

pub(crate) const DEFAULT_ROUNDS: usize = 3;
pub(crate) const DEFAULT_ROWS: usize = 600;
pub(crate) const DEFAULT_SEED: u64 = 7;

const AUC_MARGIN: f64 = 1e-4;
const LOGISTIC_LR: f64 = 0.8;
const LOGISTIC_EPOCHS: usize = 200;
const LOGISTIC_L2: f64 = 1e-4;
const TRAIN_NUMERATOR: usize = 7;
const TRAIN_DENOMINATOR: usize = 10;

const MAIN: [&str; 5] = [
    "age",
    "annual_income",
    "debt_to_income",
    "credit_history_months",
    "delinquencies_24m",
];
const INTERACTION: &str = "debt_to_income_x_delinquencies_24m";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FeaturePlan {
    Constant,
    Main,
    MainAndInteraction,
}

#[derive(Clone, Debug, PartialEq)]
struct ModelSpec {
    plan: FeaturePlan,
    learning_rate: f64,
    epochs: usize,
    l2: f64,
}

impl ModelSpec {
    fn naive() -> Self {
        Self {
            plan: FeaturePlan::Constant,
            learning_rate: 0.0,
            epochs: 0,
            l2: 0.0,
        }
    }

    fn logistic(plan: FeaturePlan) -> Self {
        Self {
            plan,
            learning_rate: LOGISTIC_LR,
            epochs: LOGISTIC_EPOCHS,
            l2: LOGISTIC_L2,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Applicant {
    features: [f64; 5],
    defaulted: u8,
}

struct Table {
    columns: Vec<&'static str>,
    values: Vec<Vec<f64>>,
    labels: Vec<u8>,
}

struct FittedModel {
    plan: FeaturePlan,
    columns: Vec<&'static str>,
    bias: f64,
    weights: Vec<f64>,
    mean: Vec<f64>,
    std: Vec<f64>,
}

#[derive(Clone, Debug)]
struct Metrics {
    auc: f64,
    log_loss: f64,
}

impl std::fmt::Display for Metrics {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{:.6}", self.auc)
    }
}

pub(crate) struct CreditConfig {
    pub rows: usize,
    pub seed: u64,
    pub rounds: usize,
}

pub(crate) struct CreditRun {
    rows: Vec<Applicant>,
    model: FittedModel,
    outcome: Outcome<ModelSpec, Metrics>,
    seed: u64,
}

pub(crate) fn search(config: &CreditConfig) -> Result<CreditRun, String> {
    validate(config)?;
    let rows = ingest(config.seed, config.rows);
    let cut = split_index(rows.len());
    let outcome = {
        let (train_rows, test_rows) = rows.split_at(cut);
        keep_winner_loop(
            ModelSpec::naive(),
            "línea base ingenua",
            config.rounds,
            propose,
            |spec| run_experiment(spec, train_rows, test_rows),
            |candidate, best| candidate.auc > best.auc + AUC_MARGIN,
        )
    };
    let model = {
        let (train_rows, _) = rows.split_at(cut);
        let table = featurize(outcome.winner.plan, train_rows);
        train(&outcome.winner, &table)
    };
    Ok(CreditRun {
        rows,
        model,
        outcome,
        seed: config.seed,
    })
}

pub(crate) fn write(dir: &Path, run: &CreditRun) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|err| format!("no se pudo crear {}: {err}", dir.display()))?;
    write_file(&dir.join("applicants.csv"), &render_csv(&run.rows))?;
    write_file(&dir.join("model.json"), &render_model_json(run))?;
    write_file(
        &dir.join("experiments.tsv"),
        &render_tsv(&run.outcome.trials),
    )?;
    Ok(())
}

pub(crate) fn summary(dir: &Path, run: &CreditRun) -> String {
    let baseline = &run.outcome.trials[0].metric;
    let metric = &run.outcome.metric;
    format!(
        "riesgo crediticio (sintético)\n  filas: {rows}\n  tasa de impago: {rate:.3}\n  auc: {auc:.6} (base {base_auc:.6})\n  log_loss: {loss:.6} (base {base_loss:.6})\n  guardado: {kept}\n  directorio: {dir}\n",
        rows = run.rows.len(),
        rate = default_rate(&run.rows),
        auc = metric.auc,
        base_auc = baseline.auc,
        loss = metric.log_loss,
        base_loss = baseline.log_loss,
        kept = beats_baseline(run),
        dir = dir.display()
    )
}

fn validate(config: &CreditConfig) -> Result<(), String> {
    check_rounds(config.rounds)?;
    if config.rows < 40 {
        return Err("hacen falta al menos 40 filas".into());
    }
    if config.rows > 20_000 {
        return Err("demasiadas filas (máximo 20000)".into());
    }
    Ok(())
}

fn propose(round: usize, _current: &ModelSpec) -> (ModelSpec, String) {
    match round {
        1 => (
            ModelSpec::logistic(FeaturePlan::Main),
            "regresión logística".into(),
        ),
        2 => (
            ModelSpec::logistic(FeaturePlan::MainAndInteraction),
            "logística con interacción".into(),
        ),
        _ => (ModelSpec::naive(), "sin variables".into()),
    }
}

fn run_experiment(spec: &ModelSpec, train_rows: &[Applicant], test_rows: &[Applicant]) -> Metrics {
    let train_table = featurize(spec.plan, train_rows);
    let model = train(spec, &train_table);
    let test_table = featurize(spec.plan, test_rows);
    evaluate(&model, &test_table)
}

fn ingest(seed: u64, rows: usize) -> Vec<Applicant> {
    let mut rng = Lcg::new(seed);
    (0..rows).map(|_| sample_applicant(&mut rng)).collect()
}

fn split_index(len: usize) -> usize {
    (len * TRAIN_NUMERATOR / TRAIN_DENOMINATOR).clamp(1, len - 1)
}

fn featurize(plan: FeaturePlan, rows: &[Applicant]) -> Table {
    let columns = match plan {
        FeaturePlan::Constant => Vec::new(),
        FeaturePlan::Main => MAIN.to_vec(),
        FeaturePlan::MainAndInteraction => {
            let mut columns = MAIN.to_vec();
            columns.push(INTERACTION);
            columns
        }
    };
    let values = rows
        .iter()
        .map(|row| raw_features(plan, row))
        .collect::<Vec<_>>();
    let labels = rows.iter().map(|row| row.defaulted).collect();
    Table {
        columns,
        values,
        labels,
    }
}

fn raw_features(plan: FeaturePlan, row: &Applicant) -> Vec<f64> {
    match plan {
        FeaturePlan::Constant => Vec::new(),
        FeaturePlan::Main => row.features.to_vec(),
        FeaturePlan::MainAndInteraction => {
            let mut values = row.features.to_vec();
            values.push(row.features[2] * row.features[4]);
            values
        }
    }
}

fn train(spec: &ModelSpec, table: &Table) -> FittedModel {
    let base = positive_rate(&table.labels);
    let constant = || FittedModel {
        plan: FeaturePlan::Constant,
        columns: Vec::new(),
        bias: logit(base),
        weights: Vec::new(),
        mean: Vec::new(),
        std: Vec::new(),
    };
    if spec.plan == FeaturePlan::Constant
        || table.columns.is_empty()
        || table.labels.is_empty()
        || spec.epochs == 0
        || spec.learning_rate == 0.0
    {
        return constant();
    }

    let (mean, std) = moments(&table.values);
    let inputs = table
        .values
        .iter()
        .map(|row| standardize(row, &mean, &std))
        .collect::<Vec<_>>();
    let width = table.columns.len();
    let mut weights = vec![0.0; width];
    let mut bias = logit(base);
    let count = table.labels.len() as f64;

    for _ in 0..spec.epochs {
        let mut gradient_w = vec![0.0; width];
        let mut gradient_b = 0.0;
        for (row, label) in inputs.iter().zip(&table.labels) {
            let prediction = sigmoid(dot(&weights, row) + bias);
            let error = prediction - f64::from(*label);
            for (slot, value) in gradient_w.iter_mut().zip(row) {
                *slot += error * value;
            }
            gradient_b += error;
        }
        for (weight, gradient) in weights.iter_mut().zip(&gradient_w) {
            *weight -= spec.learning_rate * (gradient / count + spec.l2 * *weight);
        }
        bias -= spec.learning_rate * (gradient_b / count);
    }

    FittedModel {
        plan: spec.plan,
        columns: table.columns.clone(),
        bias,
        weights,
        mean,
        std,
    }
}

fn evaluate(model: &FittedModel, table: &Table) -> Metrics {
    if table.labels.is_empty() {
        return Metrics {
            auc: 0.5,
            log_loss: 0.0,
        };
    }
    let mut scores = Vec::with_capacity(table.labels.len());
    let mut loss = 0.0;
    for (row, label) in table.values.iter().zip(&table.labels) {
        let probability = predict(model, row);
        scores.push(probability);
        loss += point_log_loss(probability, *label);
    }
    Metrics {
        auc: auc(&scores, &table.labels),
        log_loss: loss / table.labels.len() as f64,
    }
}

fn predict(model: &FittedModel, raw: &[f64]) -> f64 {
    if model.weights.is_empty() {
        return sigmoid(model.bias);
    }
    let mut logit_value = model.bias;
    for (((weight, value), mean), std) in model
        .weights
        .iter()
        .zip(raw)
        .zip(&model.mean)
        .zip(&model.std)
    {
        logit_value += weight * (value - mean) / std;
    }
    sigmoid(logit_value)
}

fn beats_baseline(run: &CreditRun) -> bool {
    run.outcome.metric.auc > run.outcome.trials[0].metric.auc + AUC_MARGIN
}

fn render_csv(rows: &[Applicant]) -> String {
    let mut out = String::from(
        "age,annual_income,debt_to_income,credit_history_months,delinquencies_24m,defaulted\n",
    );
    for row in rows {
        let [age, income, debt, history, delinquencies] = row.features;
        out.push_str(&format!(
            "{age:.0},{income:.0},{debt:.4},{history:.0},{delinquencies:.0},{}\n",
            row.defaulted
        ));
    }
    out
}

fn render_model_json(run: &CreditRun) -> String {
    let baseline = &run.outcome.trials[0].metric;
    let metric = &run.outcome.metric;
    format!(
        "{{\n  \"beats_baseline\": {beats},\n  \"auc\": {auc:.6},\n  \"baseline_auc\": {base_auc:.6},\n  \"log_loss\": {loss:.6},\n  \"baseline_log_loss\": {base_loss:.6},\n  \"plan\": \"{plan}\",\n  \"bias\": {bias:.6},\n  \"weights\": [{weights}],\n  \"features\": [{features}],\n  \"rows\": {rows},\n  \"seed\": {seed},\n  \"default_rate\": {rate:.6}\n}}\n",
        beats = beats_baseline(run),
        auc = metric.auc,
        base_auc = baseline.auc,
        loss = metric.log_loss,
        base_loss = baseline.log_loss,
        plan = plan_label(run.model.plan),
        bias = run.model.bias,
        weights = json_numbers(&run.model.weights),
        features = json_strings(&run.model.columns),
        rows = run.rows.len(),
        seed = run.seed,
        rate = default_rate(&run.rows)
    )
}

fn plan_label(plan: FeaturePlan) -> &'static str {
    match plan {
        FeaturePlan::Constant => "constant",
        FeaturePlan::Main => "main",
        FeaturePlan::MainAndInteraction => "main_interaction",
    }
}

fn json_numbers(values: &[f64]) -> String {
    values
        .iter()
        .map(|value| format!("{value:.6}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn json_strings(values: &[&str]) -> String {
    values
        .iter()
        .map(|value| format!("\"{value}\""))
        .collect::<Vec<_>>()
        .join(", ")
}

fn sample_applicant(rng: &mut Lcg) -> Applicant {
    let age = 21.0 + (rng.unit() * 55.0).floor();
    let annual_income = (12_000.0 + rng.unit() * 108_000.0).round();
    let debt_to_income = ((0.05 + rng.unit() * 0.80) * 10_000.0).round() / 10_000.0;
    let credit_history_months = (rng.unit() * 361.0).floor();
    let delinquencies_24m = (rng.unit() * 9.0).floor();
    let features = [
        age,
        annual_income,
        debt_to_income,
        credit_history_months,
        delinquencies_24m,
    ];
    let defaulted = u8::from(rng.unit() < sigmoid(true_logit(&features)));
    Applicant {
        features,
        defaulted,
    }
}

/// Señal fija para fabricar la etiqueta. No procede de clientes reales.
fn true_logit(features: &[f64; 5]) -> f64 {
    -1.6 + 3.2 * (features[2] - 0.35) + 0.65 * features[4]
        - 0.04 * (features[3] / 12.0)
        - 1.1 * ((features[1] / 50_000.0) - 1.0)
        + 0.03 * ((features[0] - 45.0) / 10.0)
}

fn moments(rows: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let width = rows.first().map_or(0, Vec::len);
    let count = rows.len() as f64;
    let mut mean = vec![0.0; width];
    for row in rows {
        for (slot, value) in mean.iter_mut().zip(row) {
            *slot += value;
        }
    }
    for slot in &mut mean {
        *slot /= count;
    }
    let mut std = vec![0.0; width];
    for row in rows {
        for ((slot, value), center) in std.iter_mut().zip(row).zip(&mean) {
            let delta = value - center;
            *slot += delta * delta;
        }
    }
    for slot in &mut std {
        *slot = (*slot / count).sqrt();
        if *slot < 1e-8 {
            *slot = 1.0;
        }
    }
    (mean, std)
}

fn standardize(raw: &[f64], mean: &[f64], std: &[f64]) -> Vec<f64> {
    raw.iter()
        .zip(mean)
        .zip(std)
        .map(|((value, center), scale)| (value - center) / scale)
        .collect()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        let exponent = (-value).exp();
        1.0 / (1.0 + exponent)
    } else {
        let exponent = value.exp();
        exponent / (1.0 + exponent)
    }
}

fn logit(probability: f64) -> f64 {
    let probability = probability.clamp(1e-6, 1.0 - 1e-6);
    (probability / (1.0 - probability)).ln()
}

fn point_log_loss(probability: f64, label: u8) -> f64 {
    let probability = probability.clamp(1e-12, 1.0 - 1e-12);
    if label == 1 {
        -probability.ln()
    } else {
        -(1.0 - probability).ln()
    }
}

fn positive_rate(labels: &[u8]) -> f64 {
    if labels.is_empty() {
        return 0.5;
    }
    let positives = labels.iter().filter(|label| **label == 1).count();
    positives as f64 / labels.len() as f64
}

fn default_rate(rows: &[Applicant]) -> f64 {
    let labels = rows.iter().map(|row| row.defaulted).collect::<Vec<_>>();
    positive_rate(&labels)
}

fn auc(scores: &[f64], labels: &[u8]) -> f64 {
    let mut positives = Vec::new();
    let mut negatives = Vec::new();
    for (score, label) in scores.iter().zip(labels) {
        if *label == 1 {
            positives.push(*score);
        } else {
            negatives.push(*score);
        }
    }
    if positives.is_empty() || negatives.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0;
    for positive in &positives {
        for negative in &negatives {
            if positive > negative {
                wins += 1.0;
            } else if (positive - negative).abs() <= 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / (positives.len() * negatives.len()) as f64
}

fn write_file(path: &Path, contents: &str) -> Result<(), String> {
    fs::write(path, contents)
        .map_err(|err| format!("no se pudo escribir {}: {err}", path.display()))
}

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        bits as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config(rounds: usize) -> CreditConfig {
        CreditConfig {
            rows: DEFAULT_ROWS,
            seed: DEFAULT_SEED,
            rounds,
        }
    }

    #[test]
    fn auc_of_perfect_ranking_is_one_and_constant_is_half() {
        let perfect = auc(&[0.1, 0.2, 0.8, 0.9], &[0, 0, 1, 1]);
        let reversed = auc(&[0.9, 0.8, 0.2, 0.1], &[0, 0, 1, 1]);
        let constant = auc(&[0.4, 0.4, 0.4], &[0, 1, 0]);
        assert!((perfect - 1.0).abs() < 1e-12);
        assert!((reversed - 0.0).abs() < 1e-12);
        assert!((constant - 0.5).abs() < 1e-12);
    }

    #[test]
    fn featurize_adds_interaction_only_when_requested() {
        let rows = ingest(1, 5);
        assert_eq!(featurize(FeaturePlan::Main, &rows).columns.len(), 5);
        assert_eq!(
            featurize(FeaturePlan::MainAndInteraction, &rows)
                .columns
                .len(),
            6
        );
        assert!(featurize(FeaturePlan::Constant, &rows).columns.is_empty());
    }

    #[test]
    fn synthetic_sample_has_both_classes() {
        let rows = ingest(DEFAULT_SEED, DEFAULT_ROWS);
        let positives = rows.iter().filter(|row| row.defaulted == 1).count();
        assert!(positives > 40, "positivos {positives}");
        assert!(positives + 40 < rows.len(), "positivos {positives}");
    }

    #[test]
    fn model_that_beats_naive_baseline_is_kept() {
        let run = search(&sample_config(1)).unwrap();
        let baseline = run.outcome.trials[0].metric.auc;
        let candidate = run.outcome.trials[1].metric.auc;
        assert!(
            candidate > baseline + 0.05,
            "auc {candidate} no supera la base {baseline}"
        );
        assert!(run.outcome.trials[1].kept);
        assert_eq!(run.outcome.winner.plan, FeaturePlan::Main);
        assert!(run.outcome.metric.log_loss < run.outcome.trials[0].metric.log_loss);
        assert!(beats_baseline(&run));
    }

    #[test]
    fn model_that_does_not_beat_naive_baseline_is_discarded() {
        let rows = ingest(DEFAULT_SEED, DEFAULT_ROWS);
        let (train_rows, test_rows) = rows.split_at(split_index(rows.len()));
        let outcome = keep_winner_loop(
            ModelSpec::naive(),
            "línea base ingenua",
            1,
            |_, _| (ModelSpec::naive(), "repite la línea base".into()),
            |spec| run_experiment(spec, train_rows, test_rows),
            |candidate, best| candidate.auc > best.auc + AUC_MARGIN,
        );
        assert!(!outcome.trials[1].kept);
        assert_eq!(outcome.winner.plan, FeaturePlan::Constant);
        assert!((outcome.metric.auc - 0.5).abs() < 1e-9);
    }

    #[test]
    fn later_empty_model_is_discarded() {
        let run = search(&sample_config(3)).unwrap();
        assert!(beats_baseline(&run));
        assert_ne!(run.model.plan, FeaturePlan::Constant);
        let wiped = run
            .outcome
            .trials
            .iter()
            .find(|trial| trial.description == "sin variables")
            .unwrap();
        assert!(!wiped.kept);
        assert!(wiped.metric.auc + 0.05 < run.outcome.metric.auc);
    }
}
