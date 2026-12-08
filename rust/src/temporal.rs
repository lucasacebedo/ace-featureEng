use rayon::prelude::*;
use serde::Deserialize;

const EPS: f64 = 1.0e-12;
pub const TEMPORAL_METRIC_COUNT: usize = 10;

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct TemporalGroupSpec {
    pub name: String,
    pub inputs: Vec<usize>,
    pub periods: Vec<usize>,
}

#[inline]
fn safe_ratio(num: f64, den: f64) -> f64 {
    if num.is_finite() && den.is_finite() && den.abs() > EPS {
        num / den
    } else {
        f64::NAN
    }
}

#[inline]
fn group_metrics<F>(inputs: &[usize], mut value_at: F, out: &mut [f64])
where
    F: FnMut(usize) -> f64,
{
    debug_assert_eq!(out.len(), TEMPORAL_METRIC_COUNT);
    if inputs.is_empty() {
        out.fill(f64::NAN);
        return;
    }

    let mut count = 0usize;
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    let mut sum_x = 0.0;
    let mut sum_x2 = 0.0;
    let mut sum_xy = 0.0;
    let mut first = f64::NAN;
    let mut last = f64::NAN;
    let mut min_value = f64::INFINITY;
    let mut max_value = f64::NEG_INFINITY;
    let mut peak = f64::NEG_INFINITY;
    let mut drawdown_abs: f64 = 0.0;

    let mut prev = f64::NAN;
    let mut prev_prev = f64::NAN;
    let mut gains = 0.0;
    let mut losses = 0.0;
    let mut valid_steps = 0usize;
    let mut second_sum = 0.0;
    let mut second_count = 0usize;

    let width = inputs.len();
    let recent_n = width.min(3);
    let recent_start = width - recent_n;
    let previous_start = width.saturating_sub(recent_n * 2);
    let previous_end = recent_start;
    let mut recent_sum = 0.0;
    let mut recent_count = 0usize;
    let mut previous_sum = 0.0;
    let mut previous_count = 0usize;

    for (position, &input) in inputs.iter().enumerate() {
        let value = value_at(input);
        if !value.is_finite() {
            prev_prev = prev;
            prev = f64::NAN;
            continue;
        }

        let x = position as f64;
        count += 1;
        sum += value;
        sum_sq += value * value;
        sum_x += x;
        sum_x2 += x * x;
        sum_xy += x * value;

        if !first.is_finite() {
            first = value;
        }
        last = value;
        min_value = min_value.min(value);
        max_value = max_value.max(value);
        peak = peak.max(value);
        drawdown_abs = drawdown_abs.max(peak - value);

        if position >= recent_start {
            recent_sum += value;
            recent_count += 1;
        }
        if width >= recent_n * 2 && position >= previous_start && position < previous_end {
            previous_sum += value;
            previous_count += 1;
        }

        if prev.is_finite() {
            let delta = value - prev;
            valid_steps += 1;
            if delta > 0.0 {
                gains += delta;
            } else if delta < 0.0 {
                losses -= delta;
            }
        }
        if prev.is_finite() && prev_prev.is_finite() {
            second_sum += value - 2.0 * prev + prev_prev;
            second_count += 1;
        }
        prev_prev = prev;
        prev = value;
    }

    if count == 0 {
        out.fill(f64::NAN);
        return;
    }

    let n = count as f64;
    let mean = sum / n;
    let variance = (sum_sq / n - mean * mean).max(0.0);
    let volatility = variance.sqrt();
    let denom = n * sum_x2 - sum_x * sum_x;
    let slope = if count >= 2 && denom.abs() > EPS {
        (n * sum_xy - sum_x * sum) / denom
    } else {
        f64::NAN
    };
    let acceleration = if second_count > 0 {
        second_sum / second_count as f64
    } else {
        f64::NAN
    };
    let momentum = last - first;

    let rsi = if valid_steps == 0 {
        f64::NAN
    } else {
        let avg_gain = gains / valid_steps as f64;
        let avg_loss = losses / valid_steps as f64;
        match (avg_gain > EPS, avg_loss > EPS) {
            (false, false) => 50.0,
            (true, false) => 100.0,
            (false, true) => 0.0,
            (true, true) => {
                let rs = avg_gain / avg_loss;
                100.0 - 100.0 / (1.0 + rs)
            }
        }
    };

    let span = max_value - min_value;
    let current_position = if span.is_finite() && span > EPS {
        (last - min_value) / span
    } else {
        0.5
    };
    let max_drawdown = if span.is_finite() && span > EPS {
        drawdown_abs / span
    } else {
        0.0
    };

    let recent = if recent_count > 0 {
        recent_sum / recent_count as f64
    } else {
        f64::NAN
    };
    let recent_long_ratio = safe_ratio(recent, mean);
    let recent_previous_ratio = if width >= recent_n * 2 && previous_count > 0 {
        safe_ratio(recent, previous_sum / previous_count as f64)
    } else {
        f64::NAN
    };

    out.copy_from_slice(&[
        mean,
        volatility,
        slope,
        acceleration,
        momentum,
        rsi,
        current_position,
        max_drawdown,
        recent_long_ratio,
        recent_previous_ratio,
    ]);
}

pub fn transform(data: &[f64], rows: usize, cols: usize, groups: &[TemporalGroupSpec]) -> Vec<f64> {
    if rows == 0 || groups.is_empty() {
        return Vec::new();
    }
    assert_eq!(data.len(), rows * cols);
    let output_width = groups.len() * TEMPORAL_METRIC_COUNT;
    let mut out = vec![0.0_f64; rows * output_width];
    out.par_chunks_mut(output_width)
        .enumerate()
        .for_each(|(row_index, out_row)| {
            let row = &data[row_index * cols..(row_index + 1) * cols];
            for (group_index, group) in groups.iter().enumerate() {
                let start = group_index * TEMPORAL_METRIC_COUNT;
                group_metrics(
                    &group.inputs,
                    |input| row.get(input).copied().unwrap_or(f64::NAN),
                    &mut out_row[start..start + TEMPORAL_METRIC_COUNT],
                );
            }
        });
    out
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
            let mut metrics = [0.0_f64; TEMPORAL_METRIC_COUNT];
            let mut output_iters = group_output
                .iter_mut()
                .map(|column| column.iter_mut())
                .collect::<Vec<_>>();
            for row in 0..rows {
                group_metrics(
                    &group.inputs,
                    |input| {
                        columns
                            .get(input)
                            .and_then(|values| values.get(row))
                            .copied()
                            .unwrap_or(f64::NAN)
                    },
                    &mut metrics,
                );
                for (iterator, value) in output_iters.iter_mut().zip(metrics) {
                    if let Some(slot) = iterator.next() {
                        *slot = value;
                    }
                }
            }
        });
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rising_series_has_high_rsi_and_positive_slope() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let groups = [TemporalGroupSpec {
            name: "balance".into(),
            inputs: (0..6).collect(),
            periods: (1..=6).rev().collect(),
        }];
        let out = transform(&data, 1, 6, &groups);
        assert!(out[2] > 0.0);
        assert_eq!(out[5], 100.0);
        assert_eq!(out[6], 1.0);
    }

    #[test]
    fn flat_series_has_neutral_rsi() {
        let data = [4.0, 4.0, 4.0, 4.0];
        let groups = [TemporalGroupSpec {
            name: "x".into(),
            inputs: vec![0, 1, 2, 3],
            periods: vec![4, 3, 2, 1],
        }];
        let out = transform(&data, 1, 4, &groups);
        assert_eq!(out[5], 50.0);
    }
}
