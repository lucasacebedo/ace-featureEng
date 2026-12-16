use rayon::prelude::*;

use crate::temporal::{RawAccum, TEMPORAL_METRIC_COUNT, TemporalGroupSpec, finish, write_group};

const TILE_ROWS: usize = 64;
const LANES: usize = 8;
const EPS: f64 = 1.0e-12;

struct SeriesPlan {
    start: Option<usize>,
    recent_start: usize,
    previous_start: usize,
    previous_end: usize,
    track_previous: bool,
}

pub fn try_transform(
    data: &[f64],
    rows: usize,
    cols: usize,
    groups: &[TemporalGroupSpec],
) -> Option<Vec<f64>> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return Some(unsafe { transform_avx512(data, rows, cols, groups) });
        }
    }
    let _ = (data, rows, cols, groups);
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn transform_avx512(
    data: &[f64],
    rows: usize,
    cols: usize,
    groups: &[TemporalGroupSpec],
) -> Vec<f64> {
    if rows == 0 || groups.is_empty() {
        return Vec::new();
    }
    assert_eq!(data.len(), rows * cols);
    let output_width = groups.len() * TEMPORAL_METRIC_COUNT;
    let plans: Vec<SeriesPlan> = groups
        .iter()
        .map(|group| SeriesPlan::from_inputs(&group.inputs))
        .collect();
    let max_width = groups
        .iter()
        .map(|group| group.inputs.len())
        .max()
        .unwrap_or(0);
    let mut out = allocate_output(rows * output_width);
    out.par_chunks_mut(output_width * TILE_ROWS)
        .enumerate()
        .for_each_init(
            || vec![0.0_f64; max_width.max(1) * LANES],
            |packed, (tile_index, tile_out)| {
                let row0 = tile_index * TILE_ROWS;
                let nrows = tile_out.len() / output_width;
                let simd_rows = nrows - (nrows % LANES);
                let mut local = 0usize;
                while local + LANES <= simd_rows {
                    for (group_index, (group, plan)) in groups.iter().zip(plans.iter()).enumerate()
                    {
                        pack_series(data, cols, row0 + local, &group.inputs, plan.start, packed);
                        let metrics = unsafe { eval_series(packed, group.inputs.len(), plan) };
                        store_metrics(tile_out, output_width, local, group_index, &metrics);
                    }
                    local += LANES;
                }
                for row in simd_rows..nrows {
                    let src = &data[(row0 + row) * cols..(row0 + row + 1) * cols];
                    let out_row = &mut tile_out[row * output_width..(row + 1) * output_width];
                    for (group_index, group) in groups.iter().enumerate() {
                        let start = group_index * TEMPORAL_METRIC_COUNT;
                        write_group(
                            src,
                            &group.inputs,
                            &mut out_row[start..start + TEMPORAL_METRIC_COUNT],
                        );
                    }
                }
            },
        );
    out
}

fn allocate_output(len: usize) -> Vec<f64> {
    let mut raw = Vec::<std::mem::MaybeUninit<f64>>::with_capacity(len);
    // The kernel writes every output before it is read.
    unsafe { raw.set_len(len) };
    let ptr = raw.as_mut_ptr().cast::<f64>();
    let capacity = raw.capacity();
    std::mem::forget(raw);
    unsafe { Vec::from_raw_parts(ptr, len, capacity) }
}

fn series_slots(packed: &[f64]) -> &[[f64; LANES]] {
    packed.as_chunks::<LANES>().0
}

fn pack_series(
    data: &[f64],
    cols: usize,
    row0: usize,
    inputs: &[usize],
    start: Option<usize>,
    packed: &mut [f64],
) {
    let width = inputs.len();
    if let Some(start) = start {
        let end = start + width;
        if end <= cols {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                pack_contiguous(data, cols, row0, start, width, packed);
            }
            #[cfg(not(target_arch = "x86_64"))]
            pack_contiguous_scalar(data, cols, row0, start, width, packed);
            return;
        }
    }
    for lane in 0..LANES {
        let row = &data[(row0 + lane) * cols..(row0 + lane + 1) * cols];
        for (position, &input) in inputs.iter().enumerate() {
            packed[position * LANES + lane] = row.get(input).copied().unwrap_or(f64::NAN);
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn pack_contiguous_scalar(
    data: &[f64],
    cols: usize,
    row0: usize,
    start: usize,
    width: usize,
    packed: &mut [f64],
) {
    for lane in 0..LANES {
        let src = &data[(row0 + lane) * cols + start..(row0 + lane) * cols + start + width];
        for (position, &value) in src.iter().enumerate() {
            packed[position * LANES + lane] = value;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn pack_contiguous(
    data: &[f64],
    cols: usize,
    row0: usize,
    start: usize,
    width: usize,
    packed: &mut [f64],
) {
    use std::arch::x86_64::*;
    let mut index = [0_i64; LANES];
    for (lane, slot) in index.iter_mut().enumerate() {
        *slot = (lane * cols) as i64;
    }
    let offsets = _mm512_loadu_si512(index.as_ptr().cast());
    let base = data.as_ptr().add(row0 * cols + start);
    let (slots, _) = packed.as_chunks_mut::<LANES>();
    for (position, slot) in slots.iter_mut().take(width).enumerate() {
        let value = _mm512_i64gather_pd(offsets, base.add(position), 8);
        _mm512_storeu_pd(slot.as_mut_ptr(), value);
    }
}

fn store_metrics(
    tile_out: &mut [f64],
    output_width: usize,
    local: usize,
    group_index: usize,
    metrics: &[[f64; TEMPORAL_METRIC_COUNT]; LANES],
) {
    for (lane, metric) in metrics.iter().enumerate() {
        let start = (local + lane) * output_width + group_index * TEMPORAL_METRIC_COUNT;
        tile_out[start..start + TEMPORAL_METRIC_COUNT].copy_from_slice(metric);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn eval_series(
    packed: &[f64],
    width: usize,
    plan: &SeriesPlan,
) -> [[f64; TEMPORAL_METRIC_COUNT]; LANES] {
    if width == 0 {
        return [[f64::NAN; TEMPORAL_METRIC_COUNT]; LANES];
    }
    let moments = pass_moments(packed, width);
    let extrema = pass_extrema(packed, width);
    let windows = pass_windows(packed, width, plan);
    let pairs = pass_pairs(packed, width);
    let drawdown = pass_drawdown(packed, width);
    let mut metrics = [[0.0; TEMPORAL_METRIC_COUNT]; LANES];
    for (lane, metric) in metrics.iter_mut().enumerate() {
        let raw = RawAccum {
            count: lane_f64(moments.count, lane),
            nonzero: lane_f64(moments.nonzero, lane),
            sum: lane_f64(moments.sum, lane),
            sumsq: lane_f64(moments.sumsq, lane),
            sumx: lane_f64(moments.sumx, lane),
            sumx2: lane_f64(moments.sumx2, lane),
            sumxy: lane_f64(moments.sumxy, lane),
            minimum: lane_f64(extrema.minimum, lane),
            maximum: lane_f64(extrema.maximum, lane),
            first: lane_f64(extrema.first, lane),
            last: lane_f64(extrema.last, lane),
            recent_sum: lane_f64(windows.recent_sum, lane),
            recent_count: lane_f64(windows.recent_count, lane),
            previous_sum: lane_f64(windows.previous_sum, lane),
            previous_count: lane_f64(windows.previous_count, lane),
            delta_count: lane_f64(pairs.delta_count, lane),
            delta_sum: lane_f64(pairs.delta_sum, lane),
            delta_sumx: lane_f64(pairs.delta_sumx, lane),
            delta_sumx2: lane_f64(pairs.delta_sumx2, lane),
            delta_sumxy: lane_f64(pairs.delta_sumxy, lane),
            gain_sum: lane_f64(pairs.gain_sum, lane),
            loss_sum: lane_f64(pairs.loss_sum, lane),
            max_drawdown: lane_f64(drawdown, lane),
        };
        *metric = finish(&raw, width);
    }
    metrics
}

#[cfg(target_arch = "x86_64")]
struct Moments {
    count: std::arch::x86_64::__m512d,
    nonzero: std::arch::x86_64::__m512d,
    sum: std::arch::x86_64::__m512d,
    sumsq: std::arch::x86_64::__m512d,
    sumx: std::arch::x86_64::__m512d,
    sumx2: std::arch::x86_64::__m512d,
    sumxy: std::arch::x86_64::__m512d,
}

#[cfg(target_arch = "x86_64")]
struct Extrema {
    minimum: std::arch::x86_64::__m512d,
    maximum: std::arch::x86_64::__m512d,
    first: std::arch::x86_64::__m512d,
    last: std::arch::x86_64::__m512d,
}

#[cfg(target_arch = "x86_64")]
struct Windows {
    recent_sum: std::arch::x86_64::__m512d,
    recent_count: std::arch::x86_64::__m512d,
    previous_sum: std::arch::x86_64::__m512d,
    previous_count: std::arch::x86_64::__m512d,
}

#[cfg(target_arch = "x86_64")]
struct Pairs {
    delta_count: std::arch::x86_64::__m512d,
    delta_sum: std::arch::x86_64::__m512d,
    delta_sumx: std::arch::x86_64::__m512d,
    delta_sumx2: std::arch::x86_64::__m512d,
    delta_sumxy: std::arch::x86_64::__m512d,
    gain_sum: std::arch::x86_64::__m512d,
    loss_sum: std::arch::x86_64::__m512d,
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn pass_moments(packed: &[f64], width: usize) -> Moments {
    use std::arch::x86_64::*;
    let mut count = _mm512_setzero_pd();
    let mut nonzero = _mm512_setzero_pd();
    let mut sum = _mm512_setzero_pd();
    let mut sumsq = _mm512_setzero_pd();
    let mut sumx = _mm512_setzero_pd();
    let mut sumx2 = _mm512_setzero_pd();
    let mut sumxy = _mm512_setzero_pd();
    let one = _mm512_set1_pd(1.0);
    let eps = _mm512_set1_pd(EPS);
    for (position, slot) in series_slots(packed).iter().take(width).enumerate() {
        let value = _mm512_loadu_pd(slot.as_ptr());
        let finite = finite_mask(value);
        let x = _mm512_set1_pd(position as f64);
        count = _mm512_mask_add_pd(count, finite, count, one);
        let abs = _mm512_max_pd(value, _mm512_sub_pd(_mm512_setzero_pd(), value));
        let nz = finite & _mm512_cmp_pd_mask(abs, eps, _CMP_GT_OQ);
        nonzero = _mm512_mask_add_pd(nonzero, nz, nonzero, one);
        sum = _mm512_mask_add_pd(sum, finite, sum, value);
        sumsq = _mm512_mask_add_pd(sumsq, finite, sumsq, _mm512_mul_pd(value, value));
        sumx = _mm512_mask_add_pd(sumx, finite, sumx, x);
        let x2 = _mm512_mul_pd(x, x);
        sumx2 = _mm512_mask_add_pd(sumx2, finite, sumx2, x2);
        sumxy = _mm512_mask_add_pd(sumxy, finite, sumxy, _mm512_mul_pd(x, value));
    }
    Moments {
        count,
        nonzero,
        sum,
        sumsq,
        sumx,
        sumx2,
        sumxy,
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn pass_extrema(packed: &[f64], width: usize) -> Extrema {
    use std::arch::x86_64::*;
    let mut minimum = _mm512_set1_pd(f64::INFINITY);
    let mut maximum = _mm512_set1_pd(f64::NEG_INFINITY);
    let mut first = _mm512_set1_pd(f64::NAN);
    let mut last = _mm512_set1_pd(f64::NAN);
    let mut seen = 0u8;
    for slot in series_slots(packed).iter().take(width) {
        let value = _mm512_loadu_pd(slot.as_ptr());
        let finite = finite_mask(value);
        let take_first = finite & !seen;
        first = _mm512_mask_blend_pd(take_first, first, value);
        seen |= finite;
        last = _mm512_mask_blend_pd(finite, last, value);
        minimum = _mm512_mask_min_pd(minimum, finite, minimum, value);
        maximum = _mm512_mask_max_pd(maximum, finite, maximum, value);
    }
    Extrema {
        minimum,
        maximum,
        first,
        last,
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn pass_windows(packed: &[f64], width: usize, plan: &SeriesPlan) -> Windows {
    use std::arch::x86_64::*;
    let mut recent_sum = _mm512_setzero_pd();
    let mut recent_count = _mm512_setzero_pd();
    let mut previous_sum = _mm512_setzero_pd();
    let mut previous_count = _mm512_setzero_pd();
    let one = _mm512_set1_pd(1.0);
    for (position, slot) in series_slots(packed).iter().take(width).enumerate() {
        let value = _mm512_loadu_pd(slot.as_ptr());
        let finite = finite_mask(value);
        if position >= plan.recent_start {
            recent_sum = _mm512_mask_add_pd(recent_sum, finite, recent_sum, value);
            recent_count = _mm512_mask_add_pd(recent_count, finite, recent_count, one);
        }
        if plan.track_previous && position >= plan.previous_start && position < plan.previous_end {
            previous_sum = _mm512_mask_add_pd(previous_sum, finite, previous_sum, value);
            previous_count = _mm512_mask_add_pd(previous_count, finite, previous_count, one);
        }
    }
    Windows {
        recent_sum,
        recent_count,
        previous_sum,
        previous_count,
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn pass_pairs(packed: &[f64], width: usize) -> Pairs {
    use std::arch::x86_64::*;
    let mut delta_count = _mm512_setzero_pd();
    let mut delta_sum = _mm512_setzero_pd();
    let mut delta_sumx = _mm512_setzero_pd();
    let mut delta_sumx2 = _mm512_setzero_pd();
    let mut delta_sumxy = _mm512_setzero_pd();
    let mut gain_sum = _mm512_setzero_pd();
    let mut loss_sum = _mm512_setzero_pd();
    let mut prev_value = _mm512_setzero_pd();
    let mut prev_finite = 0u8;
    let one = _mm512_set1_pd(1.0);
    let zero = _mm512_setzero_pd();
    for (position, slot) in series_slots(packed).iter().take(width).enumerate() {
        let value = _mm512_loadu_pd(slot.as_ptr());
        let finite = finite_mask(value);
        let pair = finite & prev_finite;
        let delta = _mm512_sub_pd(value, prev_value);
        let x = _mm512_set1_pd(position as f64);
        let x2 = _mm512_mul_pd(x, x);
        delta_count = _mm512_mask_add_pd(delta_count, pair, delta_count, one);
        delta_sum = _mm512_mask_add_pd(delta_sum, pair, delta_sum, delta);
        delta_sumx = _mm512_mask_add_pd(delta_sumx, pair, delta_sumx, x);
        delta_sumx2 = _mm512_mask_add_pd(delta_sumx2, pair, delta_sumx2, x2);
        delta_sumxy = _mm512_mask_add_pd(delta_sumxy, pair, delta_sumxy, _mm512_mul_pd(x, delta));
        let gain = _mm512_max_pd(delta, zero);
        let loss = _mm512_max_pd(_mm512_sub_pd(zero, delta), zero);
        gain_sum = _mm512_mask_add_pd(gain_sum, pair, gain_sum, gain);
        loss_sum = _mm512_mask_add_pd(loss_sum, pair, loss_sum, loss);
        prev_value = _mm512_mask_blend_pd(finite, prev_value, value);
        prev_finite = finite;
    }
    Pairs {
        delta_count,
        delta_sum,
        delta_sumx,
        delta_sumx2,
        delta_sumxy,
        gain_sum,
        loss_sum,
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn pass_drawdown(packed: &[f64], width: usize) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let mut peak = _mm512_set1_pd(f64::NEG_INFINITY);
    let mut max_drawdown = _mm512_setzero_pd();
    let eps = _mm512_set1_pd(EPS);
    for slot in series_slots(packed).iter().take(width) {
        let value = _mm512_loadu_pd(slot.as_ptr());
        let finite = finite_mask(value);
        peak = _mm512_mask_max_pd(peak, finite, peak, value);
        let peak_ok = _mm512_cmp_pd_mask(peak, eps, _CMP_GT_OQ);
        let drawdown = _mm512_div_pd(_mm512_sub_pd(peak, value), peak);
        let best = _mm512_max_pd(max_drawdown, drawdown);
        max_drawdown = _mm512_mask_blend_pd(finite & peak_ok, max_drawdown, best);
    }
    max_drawdown
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn finite_mask(value: std::arch::x86_64::__m512d) -> std::arch::x86_64::__mmask8 {
    use std::arch::x86_64::*;
    let delta = _mm512_sub_pd(value, value);
    _mm512_cmp_pd_mask(delta, _mm512_setzero_pd(), _CMP_EQ_OQ)
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn lane_f64(value: std::arch::x86_64::__m512d, lane: usize) -> f64 {
    use std::arch::x86_64::*;
    let mut buf = [0.0_f64; LANES];
    _mm512_storeu_pd(buf.as_mut_ptr(), value);
    buf[lane]
}

impl SeriesPlan {
    fn from_inputs(inputs: &[usize]) -> Self {
        let width = inputs.len();
        let recent_n = width.min(3);
        let recent_start = width - recent_n;
        let previous_start = width.saturating_sub(recent_n * 2);
        Self {
            start: contiguous_start(inputs),
            recent_start,
            previous_start,
            previous_end: recent_start,
            track_previous: width >= recent_n * 2,
        }
    }
}

fn contiguous_start(inputs: &[usize]) -> Option<usize> {
    let start = *inputs.first()?;
    inputs
        .iter()
        .enumerate()
        .all(|(offset, index)| *index == start + offset)
        .then_some(start)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_catalog_is_empty() {
        let groups = [TemporalGroupSpec { inputs: vec![0, 1] }];
        assert!(
            try_transform(&[], 0, 2, &groups)
                .unwrap_or_default()
                .is_empty()
        );
    }
}
