use rayon::prelude::*;
use serde::Deserialize;

const EPS: f64 = 1.0e-12;
pub const TEMPORAL_METRIC_COUNT: usize = 13;

#[derive(Debug, Clone, Deserialize)]
pub struct TemporalGroupSpec {
    pub inputs: Vec<usize>,
}

#[derive(Clone, Copy)]
pub(crate) struct RawAccum {
    pub count: f64,
    pub nonzero: f64,
    pub sum: f64,
    pub sumsq: f64,
    pub sumx: f64,
    pub sumx2: f64,
    pub sumxy: f64,
    pub minimum: f64,
    pub maximum: f64,
    pub first: f64,
    pub last: f64,
    pub recent_sum: f64,
    pub recent_count: f64,
    pub previous_sum: f64,
    pub previous_count: f64,
    pub delta_count: f64,
    pub delta_sum: f64,
    pub delta_sumx: f64,
    pub delta_sumx2: f64,
    pub delta_sumxy: f64,
    pub gain_sum: f64,
    pub loss_sum: f64,
    pub max_drawdown: f64,
}

impl RawAccum {
    fn empty() -> Self {
        Self {
            count: 0.0,
            nonzero: 0.0,
            sum: 0.0,
            sumsq: 0.0,
            sumx: 0.0,
            sumx2: 0.0,
            sumxy: 0.0,
            minimum: f64::INFINITY,
            maximum: f64::NEG_INFINITY,
            first: f64::NAN,
            last: f64::NAN,
            recent_sum: 0.0,
            recent_count: 0.0,
            previous_sum: 0.0,
            previous_count: 0.0,
            delta_count: 0.0,
            delta_sum: 0.0,
            delta_sumx: 0.0,
            delta_sumx2: 0.0,
            delta_sumxy: 0.0,
            gain_sum: 0.0,
            loss_sum: 0.0,
            max_drawdown: 0.0,
        }
    }
}

#[inline]
fn safe_ratio(num: f64, den: f64) -> f64 {
    if num.is_finite() && den.is_finite() && den.abs() > EPS {
        num / den
    } else {
        f64::NAN
    }
}

pub(crate) fn accumulate(values: &[f64]) -> RawAccum {
    let mut raw = RawAccum::empty();
    let width = values.len();
    if width == 0 {
        return raw;
    }
    let recent_n = width.min(3);
    let recent_start = width - recent_n;
    let previous_start = width.saturating_sub(recent_n * 2);
    let previous_end = recent_start;
    let track_previous = width >= recent_n * 2;
    let mut previous_finite = false;
    let mut previous_value = 0.0;
    let mut previous_pos = 0usize;
    let mut running_peak = f64::NEG_INFINITY;

    for (position, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            previous_finite = false;
            continue;
        }
        let x = position as f64;
        raw.count += 1.0;
        if value.abs() > EPS {
            raw.nonzero += 1.0;
        }
        raw.sum += value;
        raw.sumsq += value * value;
        raw.sumx += x;
        raw.sumx2 += x * x;
        raw.sumxy += x * value;
        if !raw.first.is_finite() {
            raw.first = value;
        }
        raw.last = value;
        raw.minimum = raw.minimum.min(value);
        raw.maximum = raw.maximum.max(value);
        if position >= recent_start {
            raw.recent_sum += value;
            raw.recent_count += 1.0;
        }
        if track_previous && position >= previous_start && position < previous_end {
            raw.previous_sum += value;
            raw.previous_count += 1.0;
        }
        if previous_finite && position == previous_pos + 1 {
            let delta = value - previous_value;
            raw.delta_count += 1.0;
            raw.delta_sum += delta;
            raw.delta_sumx += x;
            raw.delta_sumx2 += x * x;
            raw.delta_sumxy += x * delta;
            if delta > 0.0 {
                raw.gain_sum += delta;
            } else if delta < 0.0 {
                raw.loss_sum -= delta;
            }
        }
        previous_finite = true;
        previous_value = value;
        previous_pos = position;
        if value > running_peak {
            running_peak = value;
        }
        if running_peak > EPS {
            let drawdown = (running_peak - value) / running_peak;
            if drawdown > raw.max_drawdown {
                raw.max_drawdown = drawdown;
            }
        }
    }
    raw
}

pub(crate) fn finish(raw: &RawAccum, width: usize) -> [f64; TEMPORAL_METRIC_COUNT] {
    if raw.count == 0.0 || width == 0 {
        return [f64::NAN; TEMPORAL_METRIC_COUNT];
    }
    let n = raw.count;
    let mean = raw.sum / n;
    let variance = (raw.sumsq / n - mean * mean).max(0.0);
    let volatility = variance.sqrt();
    let denom = n * raw.sumx2 - raw.sumx * raw.sumx;
    let slope = if n >= 2.0 && denom.abs() > EPS {
        (n * raw.sumxy - raw.sumx * raw.sum) / denom
    } else {
        f64::NAN
    };
    let span = raw.maximum - raw.minimum;
    let current_position = if span.is_finite() && span > EPS {
        (raw.last - raw.minimum) / span
    } else {
        0.5
    };
    let momentum = raw.last - raw.first;
    let current_to_mean_ratio = safe_ratio(raw.last, mean);
    let recent_n = width.min(3);
    let recent_previous_ratio =
        if width >= recent_n * 2 && raw.recent_count > 0.0 && raw.previous_count > 0.0 {
            safe_ratio(
                raw.recent_sum / raw.recent_count,
                raw.previous_sum / raw.previous_count,
            )
        } else {
            f64::NAN
        };
    let acceleration = if raw.delta_count >= 2.0 {
        let n_delta = raw.delta_count;
        let delta_denom = n_delta * raw.delta_sumx2 - raw.delta_sumx * raw.delta_sumx;
        if delta_denom.abs() > EPS {
            (n_delta * raw.delta_sumxy - raw.delta_sumx * raw.delta_sum) / delta_denom
        } else {
            f64::NAN
        }
    } else {
        f64::NAN
    };
    let rsi = if raw.delta_count == 0.0 {
        f64::NAN
    } else {
        let avg_gain = raw.gain_sum / raw.delta_count;
        let avg_loss = raw.loss_sum / raw.delta_count;
        if avg_loss <= EPS {
            if avg_gain <= EPS { 50.0 } else { 100.0 }
        } else {
            100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
        }
    };
    [
        mean,
        volatility,
        slope,
        raw.minimum,
        raw.maximum,
        raw.nonzero,
        current_position,
        momentum,
        current_to_mean_ratio,
        recent_previous_ratio,
        acceleration,
        rsi,
        raw.max_drawdown,
    ]
}

pub(crate) fn metrics_slice(values: &[f64], out: &mut [f64]) {
    debug_assert_eq!(out.len(), TEMPORAL_METRIC_COUNT);
    out.copy_from_slice(&finish(&accumulate(values), values.len()));
}

pub(crate) fn write_group(row: &[f64], inputs: &[usize], out: &mut [f64]) {
    if let Some(start) = contiguous_start(inputs) {
        let end = start + inputs.len();
        if end <= row.len() {
            metrics_slice(&row[start..end], out);
            return;
        }
    }
    let mut series = Vec::with_capacity(inputs.len());
    for &input in inputs {
        series.push(row.get(input).copied().unwrap_or(f64::NAN));
    }
    metrics_slice(&series, out);
}

fn contiguous_start(inputs: &[usize]) -> Option<usize> {
    let start = *inputs.first()?;
    inputs
        .iter()
        .enumerate()
        .all(|(offset, index)| *index == start + offset)
        .then_some(start)
}

pub(crate) fn transform_scalar(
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
    const ROWS_PER_TASK: usize = 256;
    out.par_chunks_mut(output_width * ROWS_PER_TASK)
        .enumerate()
        .for_each(|(chunk_index, chunk)| {
            let row_start = chunk_index * ROWS_PER_TASK;
            let chunk_rows = chunk.len() / output_width;
            for local in 0..chunk_rows {
                let row = &data[(row_start + local) * cols..(row_start + local + 1) * cols];
                let out_row = &mut chunk[local * output_width..(local + 1) * output_width];
                for (group_index, group) in groups.iter().enumerate() {
                    let start = group_index * TEMPORAL_METRIC_COUNT;
                    write_group(
                        row,
                        &group.inputs,
                        &mut out_row[start..start + TEMPORAL_METRIC_COUNT],
                    );
                }
            }
        });
    out
}

pub fn transform(data: &[f64], rows: usize, cols: usize, groups: &[TemporalGroupSpec]) -> Vec<f64> {
    if let Some(fast) = crate::temporal_wide::try_transform(data, rows, cols, groups) {
        return fast;
    }
    transform_scalar(data, rows, cols, groups)
}

pub fn transform_columns(
    columns: &[Vec<f64>],
    rows: usize,
    groups: &[TemporalGroupSpec],
) -> Vec<Vec<f64>> {
    if rows == 0 || groups.is_empty() {
        return Vec::new();
    }
    let mut output = vec![vec![0.0_f64; rows]; groups.len() * TEMPORAL_METRIC_COUNT];
    output
        .par_chunks_mut(TEMPORAL_METRIC_COUNT)
        .zip(groups.par_iter())
        .for_each(|(group_output, group)| {
            let mut series = Vec::with_capacity(group.inputs.len());
            let mut metrics = [0.0_f64; TEMPORAL_METRIC_COUNT];
            for row in 0..rows {
                series.clear();
                for &input in &group.inputs {
                    series.push(
                        columns
                            .get(input)
                            .and_then(|values| values.get(row))
                            .copied()
                            .unwrap_or(f64::NAN),
                    );
                }
                metrics_slice(&series, &mut metrics);
                for (column, value) in group_output.iter_mut().zip(metrics) {
                    column[row] = value;
                }
            }
        });
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "actual {actual} expected {expected}"
        );
    }

    #[test]
    fn rising_series_has_positive_slope_and_full_range() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let groups = [TemporalGroupSpec {
            inputs: (0..6).collect(),
        }];
        let out = transform_scalar(&data, 1, 6, &groups);
        assert!(out[2] > 0.0);
        assert_eq!(out[4], 6.0);
        assert_eq!(out[5], 6.0);
        assert_eq!(out[6], 1.0);
        close(out[10], 0.0);
        close(out[11], 100.0);
        close(out[12], 0.0);
    }

    #[test]
    fn path_metrics_match_the_probe() {
        let data = [10.0, 8.0, 6.0, 9.0, 3.0];
        let groups = [TemporalGroupSpec {
            inputs: (0..5).collect(),
        }];
        let out = transform_scalar(&data, 1, 5, &groups);
        close(out[10], -0.7);
        close(out[11], 100.0 - (100.0 / (1.0 + 0.75 / 2.5)));
        close(out[12], 0.7);
    }

    #[test]
    fn flat_series_has_expected_business_metrics() {
        let data = [4.0, 4.0, 4.0, 4.0];
        let groups = [TemporalGroupSpec {
            inputs: vec![0, 1, 2, 3],
        }];
        let out = transform_scalar(&data, 1, 4, &groups);
        assert_eq!(out[3], 4.0);
        assert_eq!(out[4], 4.0);
        assert_eq!(out[5], 4.0);
        close(out[10], 0.0);
        close(out[11], 50.0);
        close(out[12], 0.0);
    }

    #[test]
    fn wide_kernel_matches_scalar_with_gaps() {
        let rows = 24usize;
        let cols = 36usize;
        let mut data = vec![0.0; rows * cols];
        let mut state = 0x1234_5678_u64;
        for value in &mut data {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let bits = (state >> 11) as u32;
            *value = if bits.is_multiple_of(17) {
                f64::NAN
            } else {
                f64::from(bits % 1000) - 200.0
            };
        }
        let groups = [
            TemporalGroupSpec {
                inputs: (0..12).collect(),
            },
            TemporalGroupSpec {
                inputs: (12..24).collect(),
            },
            TemporalGroupSpec {
                inputs: vec![0, 2, 5, 9, 15, 20],
            },
        ];
        let scalar = transform_scalar(&data, rows, cols, &groups);
        let Some(wide) = crate::temporal_wide::try_transform(&data, rows, cols, &groups) else {
            return;
        };
        assert_eq!(scalar.len(), wide.len());
        for (index, (left, right)) in scalar.iter().zip(wide.iter()).enumerate() {
            let same_nan = left.is_nan() && right.is_nan();
            let close = (left - right).abs() <= 1e-8;
            assert!(
                same_nan || close,
                "index {index}: scalar {left} wide {right}"
            );
        }
    }
}
