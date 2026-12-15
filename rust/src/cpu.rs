use std::collections::HashMap;
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::types::{FeatureSpec, Operator};

const EPS: f64 = 1.0e-12;

const INTEGER_LUT_LIMIT: usize = 4_096;

fn signed_log_lut() -> &'static Vec<f64> {
    static LUT: OnceLock<Vec<f64>> = OnceLock::new();
    LUT.get_or_init(|| {
        (0..=INTEGER_LUT_LIMIT)
            .map(|value| (value as f64).ln_1p())
            .collect()
    })
}

#[inline]
pub(crate) fn signed_log1p_fast(value: f64) -> f64 {
    if !value.is_finite() {
        return f64::NAN;
    }
    let abs = value.abs();
    if abs <= INTEGER_LUT_LIMIT as f64 {
        let rounded = abs.round();
        if (abs - rounded).abs() <= f64::EPSILON * abs.max(1.0) * 4.0 {
            let mapped = signed_log_lut()[rounded as usize];
            return value.signum() * mapped;
        }
    }
    value.signum() * abs.ln_1p()
}

#[inline]
fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E3779B97F4A7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
    value ^ (value >> 31)
}

#[inline]
fn bucket(value: f64, bins: usize) -> u64 {
    if !value.is_finite() {
        return bins as u64;
    }
    if value <= 0.0 {
        return 0;
    }
    let scaled = (value.ln_1p() * std::f64::consts::LOG2_E).floor();
    (scaled as usize).min(bins.saturating_sub(1)) as u64
}

#[inline]
fn cross_hash<F>(inputs: &[usize], value: &F) -> f64
where
    F: Fn(usize) -> f64,
{
    let mut state = 0xA0761D6478BD642Fu64;
    for (position, &input) in inputs.iter().enumerate() {
        let current = value(input);
        let token = if current.is_finite() {
            bucket(current.abs(), 16)
                ^ current
                    .to_bits()
                    .rotate_left((position as u32 * 7) % u64::BITS)
        } else {
            0xDEADBEEFCAFEBABEu64
        };
        state = splitmix64(state ^ token ^ position as u64);
    }
    (state & ((1u64 << 52) - 1)) as f64
}

#[inline]
pub(crate) fn compute<F>(spec: &FeatureSpec, value: F) -> f64
where
    F: Fn(usize) -> f64,
{
    match spec.operator {
        Operator::Identity => value(spec.inputs[0]),
        Operator::SafeRatio => {
            let numerator = value(spec.inputs[0]);
            let denominator = value(spec.inputs[1]);
            if !numerator.is_finite() || !denominator.is_finite() || denominator.abs() <= EPS {
                f64::NAN
            } else {
                numerator / denominator
            }
        }
        Operator::Difference => value(spec.inputs[0]) - value(spec.inputs[1]),
        Operator::Product => value(spec.inputs[0]) * value(spec.inputs[1]),
        Operator::Mean => {
            let mut sum = 0.0;
            let mut count = 0usize;
            for &input in &spec.inputs {
                let current = value(input);
                if current.is_finite() {
                    sum += current;
                    count += 1;
                }
            }
            if count > 0 {
                sum / count as f64
            } else {
                f64::NAN
            }
        }
        Operator::Sum => {
            let mut sum = 0.0;
            let mut count = 0usize;
            for &input in &spec.inputs {
                let current = value(input);
                if current.is_finite() {
                    sum += current;
                    count += 1;
                }
            }
            if count > 0 { sum } else { f64::NAN }
        }
        Operator::Minimum => {
            let mut result = f64::INFINITY;
            let mut found = false;
            for &input in &spec.inputs {
                let current = value(input);
                if current.is_finite() {
                    result = result.min(current);
                    found = true;
                }
            }
            if found { result } else { f64::NAN }
        }
        Operator::Maximum => {
            let mut result = f64::NEG_INFINITY;
            let mut found = false;
            for &input in &spec.inputs {
                let current = value(input);
                if current.is_finite() {
                    result = result.max(current);
                    found = true;
                }
            }
            if found { result } else { f64::NAN }
        }
        Operator::NonzeroCount => {
            let mut observed = 0usize;
            let mut count = 0usize;
            for &input in &spec.inputs {
                let current = value(input);
                if current.is_finite() {
                    observed += 1;
                    if current.abs() > EPS {
                        count += 1;
                    }
                }
            }
            if observed > 0 { count as f64 } else { f64::NAN }
        }
        Operator::SumRatio => {
            if spec.inputs.len() < 2 || !spec.inputs.len().is_multiple_of(2) {
                f64::NAN
            } else {
                let split = spec.inputs.len() / 2;
                let mut num_sum = 0.0;
                let mut den_sum = 0.0;
                let mut num_count = 0usize;
                let mut den_count = 0usize;
                for &input in &spec.inputs[..split] {
                    let current = value(input);
                    if current.is_finite() {
                        num_sum += current;
                        num_count += 1;
                    }
                }
                for &input in &spec.inputs[split..] {
                    let current = value(input);
                    if current.is_finite() {
                        den_sum += current;
                        den_count += 1;
                    }
                }
                if num_count > 0 && den_count > 0 && den_sum.abs() > EPS {
                    num_sum / den_sum
                } else {
                    f64::NAN
                }
            }
        }
        Operator::CountEqualOne
        | Operator::CountGeOne
        | Operator::CountGeTwo
        | Operator::CountGeThree => {
            let threshold = match spec.operator {
                Operator::CountGeTwo => 2.0,
                Operator::CountGeThree => 3.0,
                _ => 1.0,
            };
            let mut observed = 0usize;
            let mut count = 0usize;
            for &input in &spec.inputs {
                let current = value(input);
                if current.is_finite() {
                    observed += 1;
                    let hit = match spec.operator {
                        Operator::CountEqualOne => (current - 1.0).abs() <= EPS,
                        _ => current >= threshold,
                    };
                    if hit {
                        count += 1;
                    }
                }
            }
            if observed > 0 { count as f64 } else { f64::NAN }
        }
        Operator::FirstPaymentDefault => {
            if spec.inputs.len() < 2 {
                f64::NAN
            } else {
                let delinquency = value(spec.inputs[0]);
                let tenure_months = value(spec.inputs[1]);
                if delinquency.is_finite() && tenure_months.is_finite() {
                    f64::from(delinquency > 0.0 && (tenure_months - 1.0).abs() <= EPS)
                } else {
                    f64::NAN
                }
            }
        }
        Operator::SignedLog1p => signed_log1p_fast(value(spec.inputs[0])),
        Operator::PositiveFlag => {
            let input = value(spec.inputs[0]);
            f64::from(input.is_finite() && input > 0.0)
        }
        Operator::MissingFlag => f64::from(!value(spec.inputs[0]).is_finite()),
        Operator::RecencyBucket => bucket(value(spec.inputs[0]), 8) as f64,
        Operator::SeverityBucket => {
            let input = value(spec.inputs[0]);
            if input.is_finite() {
                input.max(0.0).floor().min(5.0)
            } else {
                6.0
            }
        }
        Operator::CrossHash => cross_hash(&spec.inputs, &value),
    }
}

pub fn transform(data: &[f64], rows: usize, cols: usize, specs: &[FeatureSpec]) -> Vec<f64> {
    if rows == 0 || specs.is_empty() {
        return Vec::new();
    }
    assert_eq!(data.len(), rows * cols);
    let mut output = vec![0.0_f64; rows * specs.len()];
    output
        .par_chunks_mut(specs.len())
        .enumerate()
        .for_each(|(row_index, out_row)| {
            let row = &data[row_index * cols..(row_index + 1) * cols];
            for (feature_index, spec) in specs.iter().enumerate() {
                out_row[feature_index] =
                    compute(spec, |column| row.get(column).copied().unwrap_or(f64::NAN));
            }
        });
    output
}

#[allow(dead_code)]
pub fn transform_accessor<F>(rows: usize, specs: &[FeatureSpec], value_at: F) -> Vec<Vec<f64>>
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    specs
        .par_iter()
        .map(|spec| {
            let mut output = Vec::with_capacity(rows);
            match spec.operator {
                Operator::SignedLog1p if spec.inputs.len() == 1 => {
                    let input = spec.inputs[0];
                    for row in 0..rows {
                        output.push(signed_log1p_fast(value_at(input, row)));
                    }
                }
                Operator::MissingFlag if spec.inputs.len() == 1 => {
                    let input = spec.inputs[0];
                    for row in 0..rows {
                        output.push(f64::from(!value_at(input, row).is_finite()));
                    }
                }
                Operator::PositiveFlag if spec.inputs.len() == 1 => {
                    let input = spec.inputs[0];
                    for row in 0..rows {
                        let value = value_at(input, row);
                        output.push(f64::from(value.is_finite() && value > 0.0));
                    }
                }
                Operator::Difference if spec.inputs.len() == 2 => {
                    let left = spec.inputs[0];
                    let right = spec.inputs[1];
                    for row in 0..rows {
                        output.push(value_at(left, row) - value_at(right, row));
                    }
                }
                Operator::Product if spec.inputs.len() == 2 => {
                    let left = spec.inputs[0];
                    let right = spec.inputs[1];
                    for row in 0..rows {
                        output.push(value_at(left, row) * value_at(right, row));
                    }
                }
                Operator::SafeRatio if spec.inputs.len() == 2 => {
                    let numerator = spec.inputs[0];
                    let denominator = spec.inputs[1];
                    for row in 0..rows {
                        let num = value_at(numerator, row);
                        let den = value_at(denominator, row);
                        output.push(
                            if !num.is_finite() || !den.is_finite() || den.abs() <= EPS {
                                f64::NAN
                            } else {
                                num / den
                            },
                        );
                    }
                }
                _ => {
                    for row in 0..rows {
                        output.push(compute(spec, |column| value_at(column, row)));
                    }
                }
            }
            output
        })
        .collect()
}

pub fn checksum_accessor<F>(
    rows: usize,
    specs: &[FeatureSpec],
    value_at: F,
) -> f64
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    if rows == 0 || specs.is_empty() {
        return 0.0;
    }
    specs
        .par_iter()
        .enumerate()
        .map(|(feature_index, spec)| {
            let feature_weight = 1.0e-18 * (feature_index as f64 + 1.0);
            let mut checksum = 0.0_f64;
            match spec.operator {
                Operator::SignedLog1p if spec.inputs.len() == 1 => {
                    let input = spec.inputs[0];
                    for row in 0..rows {
                        let value = signed_log1p_fast(value_at(input, row));
                        if value.is_finite() {
                            checksum += value * feature_weight;
                        }
                    }
                }
                Operator::MissingFlag if spec.inputs.len() == 1 => {
                    let input = spec.inputs[0];
                    for row in 0..rows {
                        checksum += f64::from(!value_at(input, row).is_finite()) * feature_weight;
                    }
                }
                Operator::PositiveFlag if spec.inputs.len() == 1 => {
                    let input = spec.inputs[0];
                    for row in 0..rows {
                        let value = value_at(input, row);
                        checksum += f64::from(value.is_finite() && value > 0.0) * feature_weight;
                    }
                }
                Operator::Difference if spec.inputs.len() == 2 => {
                    let left = spec.inputs[0];
                    let right = spec.inputs[1];
                    for row in 0..rows {
                        let value = value_at(left, row) - value_at(right, row);
                        if value.is_finite() {
                            checksum += value * feature_weight;
                        }
                    }
                }
                Operator::Product if spec.inputs.len() == 2 => {
                    let left = spec.inputs[0];
                    let right = spec.inputs[1];
                    for row in 0..rows {
                        let value = value_at(left, row) * value_at(right, row);
                        if value.is_finite() {
                            checksum += value * feature_weight;
                        }
                    }
                }
                Operator::SafeRatio if spec.inputs.len() == 2 => {
                    let numerator = spec.inputs[0];
                    let denominator = spec.inputs[1];
                    for row in 0..rows {
                        let num = value_at(numerator, row);
                        let den = value_at(denominator, row);
                        if num.is_finite() && den.is_finite() && den.abs() > EPS {
                            checksum += (num / den) * feature_weight;
                        }
                    }
                }
                _ => {
                    for row in 0..rows {
                        let value = compute(spec, |column| value_at(column, row));
                        if value.is_finite() {
                            checksum += value * feature_weight;
                        }
                    }
                }
            }
            std::hint::black_box(checksum)
        })
        .sum()
}

const OPERATOR_COUNT: usize = 21;
const OPERATORS: [Operator; OPERATOR_COUNT] = [
    Operator::Identity,
    Operator::SafeRatio,
    Operator::Difference,
    Operator::Product,
    Operator::Mean,
    Operator::Sum,
    Operator::Minimum,
    Operator::Maximum,
    Operator::NonzeroCount,
    Operator::SumRatio,
    Operator::CountEqualOne,
    Operator::CountGeOne,
    Operator::CountGeTwo,
    Operator::CountGeThree,
    Operator::FirstPaymentDefault,
    Operator::SignedLog1p,
    Operator::PositiveFlag,
    Operator::MissingFlag,
    Operator::RecencyBucket,
    Operator::SeverityBucket,
    Operator::CrossHash,
];

#[inline]
fn operator_index(operator: Operator) -> usize {
    match operator {
        Operator::Identity => 0,
        Operator::SafeRatio => 1,
        Operator::Difference => 2,
        Operator::Product => 3,
        Operator::Mean => 4,
        Operator::Sum => 5,
        Operator::Minimum => 6,
        Operator::Maximum => 7,
        Operator::NonzeroCount => 8,
        Operator::SumRatio => 9,
        Operator::CountEqualOne => 10,
        Operator::CountGeOne => 11,
        Operator::CountGeTwo => 12,
        Operator::CountGeThree => 13,
        Operator::FirstPaymentDefault => 14,
        Operator::SignedLog1p => 15,
        Operator::PositiveFlag => 16,
        Operator::MissingFlag => 17,
        Operator::RecencyBucket => 18,
        Operator::SeverityBucket => 19,
        Operator::CrossHash => 20,
    }
}

#[derive(Debug)]
pub struct FusedChecksumGroup {
    inputs: Vec<usize>,
    operations: Vec<(Operator, f64)>,
}

#[derive(Debug)]
pub struct FusedChecksumProgram {
    groups: Vec<FusedChecksumGroup>,
}

pub fn compile_checksum_program(specs: &[FeatureSpec]) -> FusedChecksumProgram {
    let mut grouped: HashMap<Vec<usize>, [f64; OPERATOR_COUNT]> = HashMap::new();
    for (feature_index, spec) in specs.iter().enumerate() {
        let weights = grouped
            .entry(spec.inputs.clone())
            .or_insert([0.0; OPERATOR_COUNT]);
        weights[operator_index(spec.operator)] +=
            1.0e-18 * (feature_index as f64 + 1.0);
    }
    let groups = grouped
        .into_iter()
        .map(|(inputs, weights)| {
            let operations = OPERATORS
                .iter()
                .copied()
                .enumerate()
                .filter_map(|(index, operator)| {
                    let weight = weights[index];
                    (weight != 0.0).then_some((operator, weight))
                })
                .collect();
            FusedChecksumGroup { inputs, operations }
        })
        .collect();
    FusedChecksumProgram { groups }
}

#[inline]
fn cross_hash_loaded(values: &[f64]) -> f64 {
    let mut state = 0xA0761D6478BD642Fu64;
    for (position, &current) in values.iter().enumerate() {
        let token = if current.is_finite() {
            bucket(current.abs(), 16)
                ^ current
                    .to_bits()
                    .rotate_left((position as u32 * 7) % u64::BITS)
        } else {
            0xDEADBEEFCAFEBABEu64
        };
        state = splitmix64(state ^ token ^ position as u64);
    }
    (state & ((1u64 << 52) - 1)) as f64
}

#[inline]
fn compute_loaded(operator: Operator, values: &[f64]) -> f64 {
    match operator {
        Operator::Identity => values.first().copied().unwrap_or(f64::NAN),
        Operator::SafeRatio => {
            if values.len() < 2 {
                return f64::NAN;
            }
            let numerator = values[0];
            let denominator = values[1];
            if !numerator.is_finite()
                || !denominator.is_finite()
                || denominator.abs() <= EPS
            {
                f64::NAN
            } else {
                numerator / denominator
            }
        }
        Operator::Difference => {
            if values.len() < 2 {
                f64::NAN
            } else {
                values[0] - values[1]
            }
        }
        Operator::Product => {
            if values.len() < 2 {
                f64::NAN
            } else {
                values[0] * values[1]
            }
        }
        Operator::Mean | Operator::Sum => {
            let mut sum = 0.0;
            let mut count = 0usize;
            for &value in values {
                if value.is_finite() {
                    sum += value;
                    count += 1;
                }
            }
            if count == 0 {
                f64::NAN
            } else if operator == Operator::Mean {
                sum / count as f64
            } else {
                sum
            }
        }
        Operator::Minimum => {
            let mut result = f64::INFINITY;
            let mut found = false;
            for &value in values {
                if value.is_finite() {
                    result = result.min(value);
                    found = true;
                }
            }
            if found { result } else { f64::NAN }
        }
        Operator::Maximum => {
            let mut result = f64::NEG_INFINITY;
            let mut found = false;
            for &value in values {
                if value.is_finite() {
                    result = result.max(value);
                    found = true;
                }
            }
            if found { result } else { f64::NAN }
        }
        Operator::NonzeroCount => {
            let mut observed = 0usize;
            let mut count = 0usize;
            for &value in values {
                if value.is_finite() {
                    observed += 1;
                    if value.abs() > EPS {
                        count += 1;
                    }
                }
            }
            if observed > 0 { count as f64 } else { f64::NAN }
        }
        Operator::SumRatio => {
            if values.len() < 2 || !values.len().is_multiple_of(2) {
                f64::NAN
            } else {
                let split = values.len() / 2;
                let mut num_sum = 0.0;
                let mut den_sum = 0.0;
                let mut num_count = 0usize;
                let mut den_count = 0usize;
                for &value in &values[..split] {
                    if value.is_finite() {
                        num_sum += value;
                        num_count += 1;
                    }
                }
                for &value in &values[split..] {
                    if value.is_finite() {
                        den_sum += value;
                        den_count += 1;
                    }
                }
                if num_count > 0 && den_count > 0 && den_sum.abs() > EPS {
                    num_sum / den_sum
                } else {
                    f64::NAN
                }
            }
        }
        Operator::CountEqualOne
        | Operator::CountGeOne
        | Operator::CountGeTwo
        | Operator::CountGeThree => {
            let threshold = match operator {
                Operator::CountGeTwo => 2.0,
                Operator::CountGeThree => 3.0,
                _ => 1.0,
            };
            let mut observed = 0usize;
            let mut count = 0usize;
            for &value in values {
                if value.is_finite() {
                    observed += 1;
                    let hit = match operator {
                        Operator::CountEqualOne => (value - 1.0).abs() <= EPS,
                        _ => value >= threshold,
                    };
                    if hit {
                        count += 1;
                    }
                }
            }
            if observed > 0 { count as f64 } else { f64::NAN }
        }
        Operator::FirstPaymentDefault => {
            if values.len() < 2 {
                f64::NAN
            } else if values[0].is_finite() && values[1].is_finite() {
                f64::from(values[0] > 0.0 && (values[1] - 1.0).abs() <= EPS)
            } else {
                f64::NAN
            }
        }
        Operator::SignedLog1p => values
            .first()
            .copied()
            .map_or(f64::NAN, signed_log1p_fast),
        Operator::PositiveFlag => values
            .first()
            .copied()
            .map_or(0.0, |value| f64::from(value.is_finite() && value > 0.0)),
        Operator::MissingFlag => values
            .first()
            .copied()
            .map_or(1.0, |value| f64::from(!value.is_finite())),
        Operator::RecencyBucket => {
            bucket(values.first().copied().unwrap_or(f64::NAN), 8) as f64
        }
        Operator::SeverityBucket => {
            let value = values.first().copied().unwrap_or(f64::NAN);
            if value.is_finite() {
                value.max(0.0).floor().min(5.0)
            } else {
                6.0
            }
        }
        Operator::CrossHash => cross_hash_loaded(values),
    }
}

pub fn checksum_compiled_accessor<F>(
    rows: usize,
    program: &FusedChecksumProgram,
    value_at: F,
) -> f64
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    if rows == 0 || program.groups.is_empty() {
        return 0.0;
    }
    program
        .groups
        .par_iter()
        .map(|group| {
            let mut checksum = 0.0_f64;
            match group.inputs.as_slice() {
                [input] => {
                    let mut values = [0.0_f64; 1];
                    for row in 0..rows {
                        values[0] = value_at(*input, row);
                        for &(operator, weight) in &group.operations {
                            let derived = compute_loaded(operator, &values);
                            if derived.is_finite() {
                                checksum += derived * weight;
                            }
                        }
                    }
                }
                [left, right] => {
                    let mut values = [0.0_f64; 2];
                    for row in 0..rows {
                        values[0] = value_at(*left, row);
                        values[1] = value_at(*right, row);
                        for &(operator, weight) in &group.operations {
                            let derived = compute_loaded(operator, &values);
                            if derived.is_finite() {
                                checksum += derived * weight;
                            }
                        }
                    }
                }
                _ => {
                    let mut values = vec![0.0_f64; group.inputs.len()];
                    for row in 0..rows {
                        for (position, input) in group.inputs.iter().copied().enumerate() {
                            values[position] = value_at(input, row);
                        }
                        for &(operator, weight) in &group.operations {
                            let derived = compute_loaded(operator, &values);
                            if derived.is_finite() {
                                checksum += derived * weight;
                            }
                        }
                    }
                }
            }
            std::hint::black_box(checksum)
        })
        .sum()
}

pub fn checksum_accessor_fused<F>(
    rows: usize,
    specs: &[FeatureSpec],
    value_at: F,
) -> f64
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    let program = compile_checksum_program(specs);
    checksum_compiled_accessor(rows, &program, value_at)
}

#[allow(dead_code)]
pub fn transform_columns(
    columns: &[Vec<f64>],
    rows: usize,
    specs: &[FeatureSpec],
) -> Vec<Vec<f64>> {
    specs
        .par_iter()
        .map(|spec| {
            let mut output = Vec::with_capacity(rows);
            for row in 0..rows {
                output.push(compute(spec, |column| {
                    columns
                        .get(column)
                        .and_then(|values| values.get(row))
                        .copied()
                        .unwrap_or(f64::NAN)
                }));
            }
            output
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::OutputKind;

    fn ratio_spec() -> FeatureSpec {
        FeatureSpec {
            name: "ratio".into(),
            family: "ratios".into(),
            operator: Operator::SafeRatio,
            inputs: vec![0, 1],
            depth: 2,
            estimated_cardinality: 10,
            output_kind: OutputKind::Numeric,
            priority: 1.0,
        }
    }

    #[test]
    fn safe_ratio_never_panics_on_zero() {
        let output = transform(&[10.0, 0.0], 1, 2, &[ratio_spec()]);
        assert!(output[0].is_nan());
    }

    #[test]
    fn checksum_accessor_evaluates_full_graph_without_materializing_outputs() {
        let specs = vec![
            ratio_spec(),
            FeatureSpec {
                name: "log".into(),
                family: "shape".into(),
                operator: Operator::SignedLog1p,
                inputs: vec![0],
                depth: 1,
                estimated_cardinality: 4,
                output_kind: OutputKind::Numeric,
                priority: 1.0,
            },
        ];
        let columns = [vec![10.0, 9.0, 0.0], vec![2.0, 3.0, 1.0]];
        let checksum = checksum_accessor(3, &specs, |column, row| columns[column][row]);
        assert!(checksum.is_finite());
        assert_ne!(checksum, 0.0);
    }

    #[test]
    fn fused_checksum_matches_feature_parallel_checksum() {
        let specs = vec![
            ratio_spec(),
            FeatureSpec {
                name: "log".into(),
                family: "shape".into(),
                operator: Operator::SignedLog1p,
                inputs: vec![0],
                depth: 1,
                estimated_cardinality: 4,
                output_kind: OutputKind::Numeric,
                priority: 1.0,
            },
            FeatureSpec {
                name: "positive".into(),
                family: "flags".into(),
                operator: Operator::PositiveFlag,
                inputs: vec![0],
                depth: 1,
                estimated_cardinality: 2,
                output_kind: OutputKind::Flag,
                priority: 1.0,
            },
        ];
        let columns = [vec![10.0, 9.0, 0.0], vec![2.0, 3.0, 1.0]];
        let parallel = checksum_accessor(3, &specs, |column, row| columns[column][row]);
        let fused = checksum_accessor_fused(3, &specs, |column, row| columns[column][row]);
        assert!((parallel - fused).abs() <= 1.0e-24);
    }

    #[test]
    fn accessor_path_matches_columnar_path_for_common_ops() {
        let specs = vec![
            ratio_spec(),
            FeatureSpec {
                name: "log".into(),
                family: "shape".into(),
                operator: Operator::SignedLog1p,
                inputs: vec![0],
                depth: 1,
                estimated_cardinality: 4,
                output_kind: OutputKind::Numeric,
                priority: 1.0,
            },
        ];
        let columns = vec![vec![10.0, 9.0, 0.0], vec![2.0, 3.0, 1.0]];
        let expected = transform_columns(&columns, 3, &specs);
        let actual = transform_accessor(3, &specs, |column, row| columns[column][row]);
        assert_eq!(expected, actual);
    }

    #[test]
    fn columnar_path_matches_row_major_path() {
        let specs = [ratio_spec()];
        let row_major = transform(&[10.0, 2.0, 9.0, 3.0], 2, 2, &specs);
        let columns = vec![vec![10.0, 9.0], vec![2.0, 3.0]];
        let columnar = transform_columns(&columns, 2, &specs);
        assert_eq!(row_major, vec![columnar[0][0], columnar[0][1]]);
    }
}
