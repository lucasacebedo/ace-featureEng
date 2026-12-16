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
    let trusted = specs
        .iter()
        .all(|spec| spec.inputs.iter().all(|&column| column < cols));
    #[cfg(target_arch = "x86_64")]
    if trusted && std::arch::is_x86_feature_detected!("avx512f") {
        return transform_avx512(data, rows, cols, specs);
    }
    transform_scalar(data, rows, cols, specs)
}

fn transform_scalar(data: &[f64], rows: usize, cols: usize, specs: &[FeatureSpec]) -> Vec<f64> {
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

#[cfg(target_arch = "x86_64")]
struct ColumnPlan {
    columns: Vec<usize>,
    slots: Vec<u16>,
}

#[cfg(target_arch = "x86_64")]
fn column_plan(specs: &[FeatureSpec], cols: usize) -> Option<ColumnPlan> {
    let mut used = vec![false; cols];
    for spec in specs {
        for &column in &spec.inputs {
            used[column] = true;
        }
    }
    let columns = used
        .iter()
        .enumerate()
        .filter_map(|(column, seen)| seen.then_some(column))
        .collect::<Vec<_>>();
    if columns.len() > u16::MAX as usize {
        return None;
    }
    let mut slots = vec![0_u16; cols];
    for (slot, &column) in columns.iter().enumerate() {
        slots[column] = slot as u16;
    }
    Some(ColumnPlan { columns, slots })
}

#[cfg(target_arch = "x86_64")]
fn transform_avx512(data: &[f64], rows: usize, cols: usize, specs: &[FeatureSpec]) -> Vec<f64> {
    use std::mem::MaybeUninit;

    const TILE: usize = 64;
    const LANES: usize = 8;
    let Some(plan) = column_plan(specs, cols) else {
        return transform_scalar(data, rows, cols, specs);
    };
    let width = specs.len();
    let mut raw = Vec::<MaybeUninit<f64>>::with_capacity(rows * width);
    // Every lane is written before the vector is read.
    unsafe { raw.set_len(rows * width) };
    let ptr = raw.as_mut_ptr().cast::<f64>();
    let capacity = raw.capacity();
    std::mem::forget(raw);
    let mut output = unsafe { Vec::from_raw_parts(ptr, rows * width, capacity) };
    output
        .par_chunks_mut(TILE * width)
        .enumerate()
        .for_each(|(chunk, out)| {
            let row0 = chunk * TILE;
            let nrows = out.len() / width;
            let full = nrows / LANES * LANES;
            let mut packed = vec![0.0; plan.columns.len() * LANES];
            let mut local = 0;
            while local < full {
                let start = local * width;
                let end = start + LANES * width;
                unsafe {
                    pack_columns(data, cols, row0 + local, &plan.columns, &mut packed);
                    eval_block(
                        data,
                        cols,
                        row0 + local,
                        specs,
                        &packed,
                        &plan.slots,
                        &mut out[start..end],
                    );
                }
                local += LANES;
            }
            for row in full..nrows {
                let src = &data[(row0 + row) * cols..(row0 + row + 1) * cols];
                let dst = &mut out[row * width..(row + 1) * width];
                for (feature, spec) in specs.iter().enumerate() {
                    dst[feature] = compute(spec, |column| unsafe { *src.get_unchecked(column) });
                }
            }
        });
    output
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn pack_columns(
    data: &[f64],
    cols: usize,
    row0: usize,
    columns: &[usize],
    packed: &mut [f64],
) {
    use std::arch::x86_64::*;
    let mut index = [0_i64; 8];
    for (lane, slot) in index.iter_mut().enumerate() {
        *slot = (lane * cols) as i64;
    }
    let offsets = _mm512_loadu_si512(index.as_ptr().cast());
    for (slot, &column) in columns.iter().enumerate() {
        let value = gather_col(data, cols, row0, column, offsets);
        _mm512_storeu_pd(packed.as_mut_ptr().add(slot * 8), value);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn eval_block(
    data: &[f64],
    cols: usize,
    row0: usize,
    specs: &[FeatureSpec],
    packed: &[f64],
    slots: &[u16],
    out: &mut [f64],
) {
    use std::arch::x86_64::*;
    let width = specs.len();
    for (feature, spec) in specs.iter().enumerate() {
        let value = match spec.operator {
            Operator::SafeRatio if spec.inputs.len() >= 2 => {
                safe_ratio_lanes(packed, slots, spec.inputs[0], spec.inputs[1])
            }
            Operator::Difference if spec.inputs.len() >= 2 => _mm512_sub_pd(
                load_packed(packed, slots, spec.inputs[0]),
                load_packed(packed, slots, spec.inputs[1]),
            ),
            Operator::Product if spec.inputs.len() >= 2 => _mm512_mul_pd(
                load_packed(packed, slots, spec.inputs[0]),
                load_packed(packed, slots, spec.inputs[1]),
            ),
            Operator::Mean => {
                let (sum, count) = sum_columns(packed, slots, &spec.inputs);
                quotient_or_nan(sum, count)
            }
            Operator::Sum => {
                let (sum, count) = sum_columns(packed, slots, &spec.inputs);
                value_or_nan(sum, count)
            }
            Operator::Minimum => extreme_columns(packed, slots, &spec.inputs, true),
            Operator::Maximum => extreme_columns(packed, slots, &spec.inputs, false),
            Operator::SumRatio => sum_ratio_lanes(packed, slots, &spec.inputs),
            Operator::NonzeroCount => nonzero_lanes(packed, slots, &spec.inputs),
            Operator::CountEqualOne => count_lanes(packed, slots, &spec.inputs, 1.0, true),
            Operator::CountGeOne => count_lanes(packed, slots, &spec.inputs, 1.0, false),
            Operator::CountGeTwo => count_lanes(packed, slots, &spec.inputs, 2.0, false),
            Operator::CountGeThree => count_lanes(packed, slots, &spec.inputs, 3.0, false),
            Operator::FirstPaymentDefault if spec.inputs.len() >= 2 => {
                first_payment_lanes(packed, slots, spec.inputs[0], spec.inputs[1])
            }
            _ => {
                for lane in 0..8 {
                    let src = &data[(row0 + lane) * cols..(row0 + lane + 1) * cols];
                    out[lane * width + feature] =
                        compute(spec, |column| *src.get_unchecked(column));
                }
                continue;
            }
        };
        store_lanes(out, width, feature, value);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn gather_col(
    data: &[f64],
    cols: usize,
    row0: usize,
    col: usize,
    offsets: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let base = data.as_ptr().add(row0 * cols + col);
    _mm512_i64gather_pd(offsets, base, 8)
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn load_packed(packed: &[f64], slots: &[u16], column: usize) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let slot = *slots.get_unchecked(column) as usize;
    _mm512_loadu_pd(packed.as_ptr().add(slot * 8))
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn store_lanes(
    out: &mut [f64],
    width: usize,
    feature: usize,
    value: std::arch::x86_64::__m512d,
) {
    use std::arch::x86_64::*;
    let mut lanes = [0.0; 8];
    _mm512_storeu_pd(lanes.as_mut_ptr(), value);
    for (lane, item) in lanes.iter().enumerate() {
        out[lane * width + feature] = *item;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn safe_ratio_lanes(
    packed: &[f64],
    slots: &[u16],
    numerator: usize,
    denominator: usize,
) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let num = load_packed(packed, slots, numerator);
    let den = load_packed(packed, slots, denominator);
    let finite =
        _mm512_cmp_pd_mask(num, num, _CMP_EQ_OQ) & _mm512_cmp_pd_mask(den, den, _CMP_EQ_OQ);
    let abs = _mm512_max_pd(den, _mm512_sub_pd(_mm512_setzero_pd(), den));
    let usable = finite & _mm512_cmp_pd_mask(abs, _mm512_set1_pd(EPS), _CMP_GT_OQ);
    _mm512_mask_div_pd(_mm512_set1_pd(f64::NAN), usable, num, den)
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn sum_columns(
    packed: &[f64],
    slots: &[u16],
    inputs: &[usize],
) -> (std::arch::x86_64::__m512d, std::arch::x86_64::__m512d) {
    use std::arch::x86_64::*;
    let mut sum = _mm512_setzero_pd();
    let mut count = _mm512_setzero_pd();
    let one = _mm512_set1_pd(1.0);
    for &column in inputs {
        let value = load_packed(packed, slots, column);
        let finite = _mm512_cmp_pd_mask(value, value, _CMP_EQ_OQ);
        sum = _mm512_mask_add_pd(sum, finite, sum, value);
        count = _mm512_mask_add_pd(count, finite, count, one);
    }
    (sum, count)
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn value_or_nan(
    value: std::arch::x86_64::__m512d,
    count: std::arch::x86_64::__m512d,
) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let present = _mm512_cmp_pd_mask(count, _mm512_setzero_pd(), _CMP_GT_OQ);
    _mm512_mask_blend_pd(present, _mm512_set1_pd(f64::NAN), value)
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn quotient_or_nan(
    numerator: std::arch::x86_64::__m512d,
    denominator: std::arch::x86_64::__m512d,
) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let present = _mm512_cmp_pd_mask(denominator, _mm512_setzero_pd(), _CMP_GT_OQ);
    _mm512_mask_div_pd(_mm512_set1_pd(f64::NAN), present, numerator, denominator)
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn extreme_columns(
    packed: &[f64],
    slots: &[u16],
    inputs: &[usize],
    minimum: bool,
) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let mut result = if minimum {
        _mm512_set1_pd(f64::INFINITY)
    } else {
        _mm512_set1_pd(f64::NEG_INFINITY)
    };
    let mut count = _mm512_setzero_pd();
    let one = _mm512_set1_pd(1.0);
    for &column in inputs {
        let value = load_packed(packed, slots, column);
        let finite = _mm512_cmp_pd_mask(value, value, _CMP_EQ_OQ);
        result = if minimum {
            _mm512_mask_min_pd(result, finite, result, value)
        } else {
            _mm512_mask_max_pd(result, finite, result, value)
        };
        count = _mm512_mask_add_pd(count, finite, count, one);
    }
    value_or_nan(result, count)
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn sum_ratio_lanes(
    packed: &[f64],
    slots: &[u16],
    inputs: &[usize],
) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    if inputs.len() < 2 || !inputs.len().is_multiple_of(2) {
        return _mm512_set1_pd(f64::NAN);
    }
    let split = inputs.len() / 2;
    let (num_sum, num_count) = sum_columns(packed, slots, &inputs[..split]);
    let (den_sum, den_count) = sum_columns(packed, slots, &inputs[split..]);
    let zero = _mm512_setzero_pd();
    let num_ok = _mm512_cmp_pd_mask(num_count, zero, _CMP_GT_OQ);
    let den_count_ok = _mm512_cmp_pd_mask(den_count, zero, _CMP_GT_OQ);
    let abs = _mm512_max_pd(den_sum, _mm512_sub_pd(zero, den_sum));
    let den_ok = _mm512_cmp_pd_mask(abs, _mm512_set1_pd(EPS), _CMP_GT_OQ);
    _mm512_mask_div_pd(
        _mm512_set1_pd(f64::NAN),
        num_ok & den_count_ok & den_ok,
        num_sum,
        den_sum,
    )
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn nonzero_lanes(
    packed: &[f64],
    slots: &[u16],
    inputs: &[usize],
) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let mut count = _mm512_setzero_pd();
    let mut observed = _mm512_setzero_pd();
    let one = _mm512_set1_pd(1.0);
    let eps = _mm512_set1_pd(EPS);
    let zero = _mm512_setzero_pd();
    for &column in inputs {
        let value = load_packed(packed, slots, column);
        let finite = _mm512_cmp_pd_mask(value, value, _CMP_EQ_OQ);
        observed = _mm512_mask_add_pd(observed, finite, observed, one);
        let abs = _mm512_max_pd(value, _mm512_sub_pd(zero, value));
        let hit = finite & _mm512_cmp_pd_mask(abs, eps, _CMP_GT_OQ);
        count = _mm512_mask_add_pd(count, hit, count, one);
    }
    value_or_nan(count, observed)
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn count_lanes(
    packed: &[f64],
    slots: &[u16],
    inputs: &[usize],
    threshold: f64,
    equal_one: bool,
) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let mut count = _mm512_setzero_pd();
    let mut observed = _mm512_setzero_pd();
    let one = _mm512_set1_pd(1.0);
    let limit = _mm512_set1_pd(threshold);
    let eps = _mm512_set1_pd(EPS);
    let zero = _mm512_setzero_pd();
    for &column in inputs {
        let value = load_packed(packed, slots, column);
        let finite = _mm512_cmp_pd_mask(value, value, _CMP_EQ_OQ);
        observed = _mm512_mask_add_pd(observed, finite, observed, one);
        let hit = if equal_one {
            let delta = _mm512_sub_pd(value, one);
            let abs = _mm512_max_pd(delta, _mm512_sub_pd(zero, delta));
            finite & _mm512_cmp_pd_mask(abs, eps, _CMP_LE_OQ)
        } else {
            finite & _mm512_cmp_pd_mask(value, limit, _CMP_GE_OQ)
        };
        count = _mm512_mask_add_pd(count, hit, count, one);
    }
    value_or_nan(count, observed)
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn first_payment_lanes(
    packed: &[f64],
    slots: &[u16],
    status: usize,
    tenure: usize,
) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let delinquency = load_packed(packed, slots, status);
    let months = load_packed(packed, slots, tenure);
    let zero = _mm512_setzero_pd();
    let one = _mm512_set1_pd(1.0);
    let finite = _mm512_cmp_pd_mask(delinquency, delinquency, _CMP_EQ_OQ)
        & _mm512_cmp_pd_mask(months, months, _CMP_EQ_OQ);
    let late = _mm512_cmp_pd_mask(delinquency, zero, _CMP_GT_OQ);
    let delta = _mm512_sub_pd(months, one);
    let abs = _mm512_max_pd(delta, _mm512_sub_pd(zero, delta));
    let first_cycle = _mm512_cmp_pd_mask(abs, _mm512_set1_pd(EPS), _CMP_LE_OQ);
    let hit = _mm512_mask_blend_pd(late & first_cycle, zero, one);
    _mm512_mask_blend_pd(finite, _mm512_set1_pd(f64::NAN), hit)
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

    fn spec(operator: Operator, inputs: Vec<usize>) -> FeatureSpec {
        FeatureSpec {
            name: "feature".into(),
            family: "business".into(),
            operator,
            inputs,
            depth: 1,
            estimated_cardinality: 8,
            output_kind: OutputKind::Numeric,
            priority: 1.0,
        }
    }

    #[test]
    fn wide_business_kernel_matches_scalar_formulas() {
        let rows = 9;
        let cols = 8;
        let mut data = vec![0.0; rows * cols];
        for row in 0..rows {
            for col in 0..cols {
                data[row * cols + col] = if (row + col) % 11 == 0 {
                    f64::NAN
                } else if (row + col) % 17 == 0 {
                    f64::INFINITY
                } else if col == 3 && row % 5 == 0 {
                    0.0
                } else {
                    ((row * 17 + col * 3) % 97) as f64 - 20.0
                };
            }
        }
        let specs = vec![
            spec(Operator::SafeRatio, vec![0, 3]),
            spec(Operator::Difference, vec![1, 2]),
            spec(Operator::Product, vec![1, 2]),
            spec(Operator::Mean, vec![0, 1, 2, 3, 4, 5]),
            spec(Operator::Mean, vec![0, 2, 5]),
            spec(Operator::Sum, vec![4, 5, 6, 7]),
            spec(Operator::Minimum, vec![0, 1, 2, 3]),
            spec(Operator::Maximum, vec![0, 1, 2, 3]),
            spec(Operator::SumRatio, vec![0, 1, 2, 3, 4, 5]),
            spec(Operator::SumRatio, vec![1, 1, 1, 4, 5, 6]),
            spec(Operator::SumRatio, vec![0, 1, 2]),
            spec(Operator::CountGeOne, vec![0, 1, 2, 3, 4, 5]),
            spec(Operator::CountGeTwo, vec![0, 1, 2, 3]),
            spec(Operator::CountGeThree, vec![0, 1, 2]),
            spec(Operator::CountEqualOne, vec![0, 1, 2, 3]),
            spec(Operator::NonzeroCount, vec![0, 1, 2, 3]),
            spec(Operator::FirstPaymentDefault, vec![0, 1]),
            spec(Operator::SignedLog1p, vec![2]),
            spec(Operator::PositiveFlag, vec![2]),
            spec(Operator::MissingFlag, vec![0]),
            spec(Operator::RecencyBucket, vec![1]),
            spec(Operator::SeverityBucket, vec![2]),
            spec(Operator::Identity, vec![4]),
            spec(Operator::CrossHash, vec![0, 1]),
        ];
        let produced = transform(&data, rows, cols, &specs);
        let mut expected = vec![0.0; produced.len()];
        for row in 0..rows {
            let slice = &data[row * cols..(row + 1) * cols];
            for (feature, item) in specs.iter().enumerate() {
                expected[row * specs.len() + feature] = compute(item, |column| {
                    slice.get(column).copied().unwrap_or(f64::NAN)
                });
            }
        }
        for (actual, reference) in produced.iter().zip(expected.iter()) {
            assert!(
                actual.to_bits() == reference.to_bits() || (actual.is_nan() && reference.is_nan()),
                "{actual} != {reference}"
            );
        }
    }
}
