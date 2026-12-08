use rayon::prelude::*;

use crate::types::{FeatureSpec, Operator};

const EPS: f64 = 1.0e-12;

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

fn bucket(value: f64, bins: usize) -> u64 {
    if !value.is_finite() {
        return bins as u64;
    }
    if value <= 0.0 {
        return 0;
    }
    let z = value.ln_1p();
    let scaled = (z * 1.4426950408889634).floor();
    (scaled as usize).min(bins.saturating_sub(1)) as u64
}

fn cross_hash(values: &[f64]) -> f64 {
    let mut state = 0xA0761D6478BD642Fu64;
    for (pos, value) in values.iter().copied().enumerate() {
        let token = if value.is_finite() {
            bucket(value.abs(), 16) ^ value.to_bits().rotate_left((pos as u32 * 7) % 64)
        } else {
            0xDEADBEEFCAFEBABEu64
        };
        state = splitmix64(state ^ token ^ pos as u64);
    }
    (state & ((1u64 << 52) - 1)) as f64
}

fn compute(spec: &FeatureSpec, row: &[f64]) -> f64 {
    let v = |idx: usize| row.get(idx).copied().unwrap_or(f64::NAN);
    match spec.operator {
        Operator::SafeRatio => {
            let num = v(spec.inputs[0]);
            let den = v(spec.inputs[1]);
            if !num.is_finite() || !den.is_finite() || den.abs() <= EPS {
                f64::NAN
            } else {
                num / den
            }
        }
        Operator::Difference => v(spec.inputs[0]) - v(spec.inputs[1]),
        Operator::RelativeDifference => {
            let a = v(spec.inputs[0]);
            let b = v(spec.inputs[1]);
            if !a.is_finite() || !b.is_finite() || b.abs() <= EPS { f64::NAN } else { (a - b) / b.abs().max(EPS) }
        }
        Operator::Product => v(spec.inputs[0]) * v(spec.inputs[1]),
        Operator::SignedLog1p => {
            let x = v(spec.inputs[0]);
            if x.is_finite() { x.signum() * x.abs().ln_1p() } else { f64::NAN }
        }
        Operator::PositiveFlag => {
            let x = v(spec.inputs[0]);
            if x.is_finite() && x > 0.0 { 1.0 } else { 0.0 }
        }
        Operator::MissingFlag => if v(spec.inputs[0]).is_finite() { 0.0 } else { 1.0 },
        Operator::RecencyBucket => bucket(v(spec.inputs[0]), 8) as f64,
        Operator::SeverityBucket => {
            let x = v(spec.inputs[0]);
            if !x.is_finite() { 6.0 } else { x.max(0.0).floor().min(5.0) }
        }
        Operator::CrossHash => {
            let vals: Vec<f64> = spec.inputs.iter().map(|&idx| v(idx)).collect();
            cross_hash(&vals)
        }
    }
}

pub fn transform(data: &[f64], rows: usize, cols: usize, specs: &[FeatureSpec]) -> Vec<f64> {
    if rows == 0 || specs.is_empty() {
        return Vec::new();
    }
    assert_eq!(data.len(), rows * cols);
    let mut out = vec![0.0_f64; rows * specs.len()];
    out.par_chunks_mut(specs.len())
        .enumerate()
        .for_each(|(r, out_row)| {
            let row = &data[r * cols..(r + 1) * cols];
            for (j, spec) in specs.iter().enumerate() {
                out_row[j] = compute(spec, row);
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{FeatureSpec, OutputKind};

    #[test]
    fn safe_ratio_never_panics_on_zero() {
        let spec = FeatureSpec { name:"x".into(), family:"ratios".into(), operator:Operator::SafeRatio, inputs:vec![0,1], depth:2, estimated_cardinality:10, output_kind:OutputKind::Numeric, priority:1.0 };
        let out = transform(&[10.0, 0.0], 1, 2, &[spec]);
        assert!(out[0].is_nan());
    }
}
