use rayon::prelude::*;

use crate::temporal::{RawAccum, TEMPORAL_METRIC_COUNT, TemporalGroupSpec, finish, metrics_slice};

const TILE_ROWS: usize = 128;
const LANES: usize = 8;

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
#[allow(unsafe_op_in_unsafe_fn)]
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
    let mut out = vec![0.0_f64; rows * output_width];
    out.par_chunks_mut(output_width * TILE_ROWS)
        .enumerate()
        .for_each(|(tile_index, tile_out)| {
            let row0 = tile_index * TILE_ROWS;
            let nrows = tile_out.len() / output_width;
            let mut packed = vec![0.0_f64; cols * nrows];
            for local in 0..nrows {
                let src = &data[(row0 + local) * cols..(row0 + local + 1) * cols];
                for col in 0..cols {
                    packed[col * nrows + local] = src[col];
                }
            }
            let simd_rows = nrows - (nrows % LANES);
            for (group_index, group) in groups.iter().enumerate() {
                let mut row = 0usize;
                while row + LANES <= simd_rows {
                    write_block(
                        &packed,
                        nrows,
                        &group.inputs,
                        row,
                        tile_out,
                        output_width,
                        group_index,
                    );
                    row += LANES;
                }
            }
            for local in simd_rows..nrows {
                let src = &data[(row0 + local) * cols..(row0 + local + 1) * cols];
                let out_row = &mut tile_out[local * output_width..(local + 1) * output_width];
                for (group_index, group) in groups.iter().enumerate() {
                    let start = group_index * TEMPORAL_METRIC_COUNT;
                    let mut series = Vec::with_capacity(group.inputs.len());
                    for &input in &group.inputs {
                        series.push(src.get(input).copied().unwrap_or(f64::NAN));
                    }
                    metrics_slice(&series, &mut out_row[start..start + TEMPORAL_METRIC_COUNT]);
                }
            }
        });
    out
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn write_block(
    packed: &[f64],
    nrows: usize,
    inputs: &[usize],
    row: usize,
    tile_out: &mut [f64],
    output_width: usize,
    group_index: usize,
) {
    let metrics = lanes_from_inputs(packed, nrows, inputs, row);
    for (lane, metric) in metrics.iter().enumerate() {
        let start = (row + lane) * output_width + group_index * TEMPORAL_METRIC_COUNT;
        tile_out[start..start + TEMPORAL_METRIC_COUNT].copy_from_slice(metric);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx512f")]
unsafe fn lanes_from_inputs(
    packed: &[f64],
    nrows: usize,
    inputs: &[usize],
    row: usize,
) -> [[f64; TEMPORAL_METRIC_COUNT]; LANES] {
    use std::arch::x86_64::*;

    let width = inputs.len();
    if width == 0 || nrows == 0 {
        let nan = [f64::NAN; TEMPORAL_METRIC_COUNT];
        return [nan; LANES];
    }
    let cols = packed.len() / nrows;

    let mut acc = SimdAccum::new();
    let recent_n = width.min(3);
    let recent_start = width - recent_n;
    let previous_start = width.saturating_sub(recent_n * 2);
    let previous_end = recent_start;
    let track_previous = width >= recent_n * 2;

    for (position, &input) in inputs.iter().enumerate() {
        let value = if input < cols {
            _mm512_loadu_pd(packed.as_ptr().add(input * nrows + row))
        } else {
            _mm512_set1_pd(f64::NAN)
        };
        acc.consume(
            position,
            value,
            recent_start,
            previous_start,
            previous_end,
            track_previous,
        );
    }

    let mut metrics = [[0.0; TEMPORAL_METRIC_COUNT]; LANES];
    for (lane, metric) in metrics.iter_mut().enumerate() {
        *metric = finish(&acc.lane(lane), width);
    }
    metrics
}

#[cfg(target_arch = "x86_64")]
struct SimdAccum {
    count: std::arch::x86_64::__m512d,
    nonzero: std::arch::x86_64::__m512d,
    sum: std::arch::x86_64::__m512d,
    sumsq: std::arch::x86_64::__m512d,
    sumx: std::arch::x86_64::__m512d,
    sumx2: std::arch::x86_64::__m512d,
    sumxy: std::arch::x86_64::__m512d,
    minimum: std::arch::x86_64::__m512d,
    maximum: std::arch::x86_64::__m512d,
    first: std::arch::x86_64::__m512d,
    last: std::arch::x86_64::__m512d,
    recent_sum: std::arch::x86_64::__m512d,
    recent_count: std::arch::x86_64::__m512d,
    previous_sum: std::arch::x86_64::__m512d,
    previous_count: std::arch::x86_64::__m512d,
    delta_count: std::arch::x86_64::__m512d,
    delta_sum: std::arch::x86_64::__m512d,
    delta_sumx: std::arch::x86_64::__m512d,
    delta_sumx2: std::arch::x86_64::__m512d,
    delta_sumxy: std::arch::x86_64::__m512d,
    gain_sum: std::arch::x86_64::__m512d,
    loss_sum: std::arch::x86_64::__m512d,
    peak: std::arch::x86_64::__m512d,
    max_drawdown: std::arch::x86_64::__m512d,
    prev_value: std::arch::x86_64::__m512d,
    prev_finite: std::arch::x86_64::__mmask8,
    seen: std::arch::x86_64::__mmask8,
}

#[cfg(target_arch = "x86_64")]
impl SimdAccum {
    #[allow(unsafe_op_in_unsafe_fn)]
    #[target_feature(enable = "avx512f")]
    unsafe fn new() -> Self {
        use std::arch::x86_64::*;
        Self {
            count: _mm512_setzero_pd(),
            nonzero: _mm512_setzero_pd(),
            sum: _mm512_setzero_pd(),
            sumsq: _mm512_setzero_pd(),
            sumx: _mm512_setzero_pd(),
            sumx2: _mm512_setzero_pd(),
            sumxy: _mm512_setzero_pd(),
            minimum: _mm512_set1_pd(f64::INFINITY),
            maximum: _mm512_set1_pd(f64::NEG_INFINITY),
            first: _mm512_set1_pd(f64::NAN),
            last: _mm512_set1_pd(f64::NAN),
            recent_sum: _mm512_setzero_pd(),
            recent_count: _mm512_setzero_pd(),
            previous_sum: _mm512_setzero_pd(),
            previous_count: _mm512_setzero_pd(),
            delta_count: _mm512_setzero_pd(),
            delta_sum: _mm512_setzero_pd(),
            delta_sumx: _mm512_setzero_pd(),
            delta_sumx2: _mm512_setzero_pd(),
            delta_sumxy: _mm512_setzero_pd(),
            gain_sum: _mm512_setzero_pd(),
            loss_sum: _mm512_setzero_pd(),
            peak: _mm512_set1_pd(f64::NEG_INFINITY),
            max_drawdown: _mm512_setzero_pd(),
            prev_value: _mm512_setzero_pd(),
            prev_finite: 0,
            seen: 0,
        }
    }

    #[allow(unsafe_op_in_unsafe_fn)]
    #[target_feature(enable = "avx512f")]
    unsafe fn consume(
        &mut self,
        position: usize,
        value: std::arch::x86_64::__m512d,
        recent_start: usize,
        previous_start: usize,
        previous_end: usize,
        track_previous: bool,
    ) {
        use std::arch::x86_64::*;
        let finite = finite_mask(value);
        let one = _mm512_set1_pd(1.0);
        let zero = _mm512_setzero_pd();
        let eps = _mm512_set1_pd(1.0e-12);
        let x = _mm512_set1_pd(position as f64);
        self.count = _mm512_mask_add_pd(self.count, finite, self.count, one);
        let abs = _mm512_max_pd(value, _mm512_sub_pd(zero, value));
        let nonzero = finite & _mm512_cmp_pd_mask(abs, eps, _CMP_GT_OQ);
        self.nonzero = _mm512_mask_add_pd(self.nonzero, nonzero, self.nonzero, one);
        self.sum = _mm512_mask_add_pd(self.sum, finite, self.sum, value);
        let square = _mm512_mul_pd(value, value);
        self.sumsq = _mm512_mask_add_pd(self.sumsq, finite, self.sumsq, square);
        self.sumx = _mm512_mask_add_pd(self.sumx, finite, self.sumx, x);
        let x2 = _mm512_mul_pd(x, x);
        self.sumx2 = _mm512_mask_add_pd(self.sumx2, finite, self.sumx2, x2);
        let xy = _mm512_mul_pd(x, value);
        self.sumxy = _mm512_mask_add_pd(self.sumxy, finite, self.sumxy, xy);
        let take_first = finite & !self.seen;
        self.first = _mm512_mask_blend_pd(take_first, self.first, value);
        self.seen |= finite;
        self.last = _mm512_mask_blend_pd(finite, self.last, value);
        let min_v = _mm512_min_pd(self.minimum, value);
        self.minimum = _mm512_mask_blend_pd(finite, self.minimum, min_v);
        let max_v = _mm512_max_pd(self.maximum, value);
        self.maximum = _mm512_mask_blend_pd(finite, self.maximum, max_v);
        if position >= recent_start {
            self.recent_sum = _mm512_mask_add_pd(self.recent_sum, finite, self.recent_sum, value);
            self.recent_count =
                _mm512_mask_add_pd(self.recent_count, finite, self.recent_count, one);
        }
        if track_previous && position >= previous_start && position < previous_end {
            self.previous_sum =
                _mm512_mask_add_pd(self.previous_sum, finite, self.previous_sum, value);
            self.previous_count =
                _mm512_mask_add_pd(self.previous_count, finite, self.previous_count, one);
        }
        let pair = finite & self.prev_finite;
        let delta = _mm512_sub_pd(value, self.prev_value);
        self.delta_count = _mm512_mask_add_pd(self.delta_count, pair, self.delta_count, one);
        self.delta_sum = _mm512_mask_add_pd(self.delta_sum, pair, self.delta_sum, delta);
        self.delta_sumx = _mm512_mask_add_pd(self.delta_sumx, pair, self.delta_sumx, x);
        self.delta_sumx2 = _mm512_mask_add_pd(self.delta_sumx2, pair, self.delta_sumx2, x2);
        let xd = _mm512_mul_pd(x, delta);
        self.delta_sumxy = _mm512_mask_add_pd(self.delta_sumxy, pair, self.delta_sumxy, xd);
        let gain = _mm512_max_pd(delta, zero);
        let loss = _mm512_max_pd(_mm512_sub_pd(zero, delta), zero);
        self.gain_sum = _mm512_mask_add_pd(self.gain_sum, pair, self.gain_sum, gain);
        self.loss_sum = _mm512_mask_add_pd(self.loss_sum, pair, self.loss_sum, loss);
        self.prev_value = _mm512_mask_blend_pd(finite, self.prev_value, value);
        self.prev_finite = finite;
        let new_peak = _mm512_max_pd(self.peak, value);
        self.peak = _mm512_mask_blend_pd(finite, self.peak, new_peak);
        let peak_ok = _mm512_cmp_pd_mask(self.peak, eps, _CMP_GT_OQ);
        let dd_mask = finite & peak_ok;
        let drawdown = _mm512_div_pd(_mm512_sub_pd(self.peak, value), self.peak);
        let best = _mm512_max_pd(self.max_drawdown, drawdown);
        self.max_drawdown = _mm512_mask_blend_pd(dd_mask, self.max_drawdown, best);
    }

    #[allow(unsafe_op_in_unsafe_fn)]
    #[target_feature(enable = "avx512f")]
    unsafe fn lane(&self, lane: usize) -> RawAccum {
        RawAccum {
            count: lane_f64(self.count, lane),
            nonzero: lane_f64(self.nonzero, lane),
            sum: lane_f64(self.sum, lane),
            sumsq: lane_f64(self.sumsq, lane),
            sumx: lane_f64(self.sumx, lane),
            sumx2: lane_f64(self.sumx2, lane),
            sumxy: lane_f64(self.sumxy, lane),
            minimum: lane_f64(self.minimum, lane),
            maximum: lane_f64(self.maximum, lane),
            first: lane_f64(self.first, lane),
            last: lane_f64(self.last, lane),
            recent_sum: lane_f64(self.recent_sum, lane),
            recent_count: lane_f64(self.recent_count, lane),
            previous_sum: lane_f64(self.previous_sum, lane),
            previous_count: lane_f64(self.previous_count, lane),
            delta_count: lane_f64(self.delta_count, lane),
            delta_sum: lane_f64(self.delta_sum, lane),
            delta_sumx: lane_f64(self.delta_sumx, lane),
            delta_sumx2: lane_f64(self.delta_sumx2, lane),
            delta_sumxy: lane_f64(self.delta_sumxy, lane),
            gain_sum: lane_f64(self.gain_sum, lane),
            loss_sum: lane_f64(self.loss_sum, lane),
            max_drawdown: lane_f64(self.max_drawdown, lane),
        }
    }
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
