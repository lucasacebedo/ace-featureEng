use rayon::prelude::*;

use crate::types::{FeatureSpec, Operator};

const EPS: f64 = 1.0e-12;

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
fn compute<F>(spec: &FeatureSpec, value: F) -> f64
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
            if count > 0 { sum / count as f64 } else { f64::NAN }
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
            if spec.inputs.len() < 2 || spec.inputs.len() % 2 != 0 {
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
        Operator::SignedLog1p => {
            let input = value(spec.inputs[0]);
            if input.is_finite() {
                input.signum() * input.abs().ln_1p()
            } else {
                f64::NAN
            }
        }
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

pub fn transform_accessor<F>(
    rows: usize,
    specs: &[FeatureSpec],
    value_at: F,
) -> Vec<Vec<f64>>
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    specs
        .par_iter()
        .map(|spec| {
            let mut output = Vec::with_capacity(rows);
            for row in 0..rows {
                output.push(compute(spec, |column| value_at(column, row)));
            }
            output
        })
        .collect()
}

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
    fn columnar_path_matches_row_major_path() {
        let specs = [ratio_spec()];
        let row_major = transform(&[10.0, 2.0, 9.0, 3.0], 2, 2, &specs);
        let columns = vec![vec![10.0, 9.0], vec![2.0, 3.0]];
        let columnar = transform_columns(&columns, 2, &specs);
        assert_eq!(row_major, vec![columnar[0][0], columnar[0][1]]);
    }
}
