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
pub(crate) fn group_metrics<F>(inputs: &[usize], mut value_at: F, out: &mut [f64])
where
    F: FnMut(usize) -> f64,
{
    debug_assert_eq!(out.len(), TEMPORAL_METRIC_COUNT);
    if inputs.is_empty() {
        out.fill(f64::NAN);
        return;
    }

    let mut count = 0usize;
    let mut nonzero_count = 0usize;
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    let mut sum_x = 0.0;
    let mut sum_x2 = 0.0;
    let mut sum_xy = 0.0;
    let mut first = f64::NAN;
    let mut last = f64::NAN;
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;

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
            continue;
        }

        let x = position as f64;
        count += 1;
        if value.abs() > EPS {
            nonzero_count += 1;
        }
        sum += value;
        sum_sq += value * value;
        sum_x += x;
        sum_x2 += x * x;
        sum_xy += x * value;

        if !first.is_finite() {
            first = value;
        }
        last = value;
        minimum = minimum.min(value);
        maximum = maximum.max(value);

        if position >= recent_start {
            recent_sum += value;
            recent_count += 1;
        }
        if width >= recent_n * 2 && position >= previous_start && position < previous_end {
            previous_sum += value;
            previous_count += 1;
        }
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
    let span = maximum - minimum;
    let current_position = if span.is_finite() && span > EPS {
        (last - minimum) / span
    } else {
        0.5
    };
    let momentum = last - first;
    let current_to_mean_ratio = safe_ratio(last, mean);

    let recent_previous_ratio = if width >= recent_n * 2
        && recent_count > 0
        && previous_count > 0
    {
        safe_ratio(
            recent_sum / recent_count as f64,
            previous_sum / previous_count as f64,
        )
    } else {
        f64::NAN
    };

    out.copy_from_slice(&[
        mean,
        volatility,
        slope,
        minimum,
        maximum,
        nonzero_count as f64,
        current_position,
        momentum,
        current_to_mean_ratio,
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

pub fn transform_selected<F>(
    rows: usize,
    groups: &[TemporalGroupSpec],
    selected: &[usize],
    value_at: F,
) -> Vec<Vec<f64>>
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    if rows == 0 || groups.is_empty() || selected.is_empty() {
        return vec![Vec::new(); selected.len()];
    }

    let mut by_group = vec![Vec::<(usize, usize)>::new(); groups.len()];
    for (output_index, &flat_index) in selected.iter().enumerate() {
        let group_index = flat_index / TEMPORAL_METRIC_COUNT;
        let metric_index = flat_index % TEMPORAL_METRIC_COUNT;
        if group_index < by_group.len() {
            by_group[group_index].push((output_index, metric_index));
        }
    }

    let chunks: Vec<Vec<(usize, Vec<f64>)>> = by_group
        .into_par_iter()
        .enumerate()
        .filter(|(_, requested)| !requested.is_empty())
        .map(|(group_index, requested)| {
            let group = &groups[group_index];
            let mut columns = requested
                .iter()
                .map(|(output_index, _)| (*output_index, Vec::with_capacity(rows)))
                .collect::<Vec<_>>();
            let mut metrics = [0.0_f64; TEMPORAL_METRIC_COUNT];
            for row in 0..rows {
                group_metrics(
                    &group.inputs,
                    |input| value_at(input, row),
                    &mut metrics,
                );
                for ((_, metric_index), (_, column)) in
                    requested.iter().zip(columns.iter_mut())
                {
                    column.push(metrics[*metric_index]);
                }
            }
            columns
        })
        .collect();

    let mut output = vec![Vec::new(); selected.len()];
    for chunk in chunks {
        for (index, values) in chunk {
            output[index] = values;
        }
    }
    output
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
        assert_eq!(out[4], 6.0);
        assert_eq!(out[5], 6.0);
        assert_eq!(out[6], 1.0);
    }

    #[test]
    fn flat_series_has_expected_business_metrics() {
        let data = [4.0, 4.0, 4.0, 4.0];
        let groups = [TemporalGroupSpec {
            name: "x".into(),
            inputs: vec![0, 1, 2, 3],
            periods: vec![4, 3, 2, 1],
        }];
        let out = transform(&data, 1, 4, &groups);
        assert_eq!(out[3], 4.0);
        assert_eq!(out[4], 4.0);
        assert_eq!(out[5], 4.0);
    }
}
