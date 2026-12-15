//! Mergeable sufficient-state reducer for long banking histories.
//!
//! A source adapter feeds ordered observations. States can be merged across
//! contiguous partitions without retaining or materialising raw history.

const TAIL_CAPACITY: usize = 12;

#[derive(Clone, Debug)]
pub struct TemporalState {
    rows: u64,
    finite: u64,
    nonzero: u64,
    sum: f64,
    sumsq: f64,
    sum_t: f64,
    sum_t2: f64,
    sum_tx: f64,
    min: f64,
    max: f64,
    first: f64,
    last: f64,
    has_first: bool,
    tail: [f64; TAIL_CAPACITY],
    tail_len: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TemporalMetrics {
    pub mean: f64,
    pub volatility: f64,
    pub slope: f64,
    pub min: f64,
    pub max: f64,
    pub nonzero_count: f64,
    pub current_position: f64,
    pub momentum: f64,
    pub current_to_mean: f64,
    pub recent_to_previous: f64,
}

impl Default for TemporalState {
    fn default() -> Self {
        Self {
            rows: 0, finite: 0, nonzero: 0, sum: 0.0, sumsq: 0.0,
            sum_t: 0.0, sum_t2: 0.0, sum_tx: 0.0,
            min: f64::INFINITY, max: f64::NEG_INFINITY,
            first: f64::NAN, last: f64::NAN, has_first: false,
            tail: [f64::NAN; TAIL_CAPACITY], tail_len: 0,
        }
    }
}

impl TemporalState {
    #[inline]
    pub fn update(&mut self, value: f64) {
        let t = self.rows as f64;
        self.rows += 1;
        if value.is_finite() {
            self.finite += 1;
            self.sum += value;
            self.sumsq += value * value;
            self.sum_t += t;
            self.sum_t2 += t * t;
            self.sum_tx += t * value;
            self.min = self.min.min(value);
            self.max = self.max.max(value);
            if value != 0.0 { self.nonzero += 1; }
            if !self.has_first { self.first = value; self.has_first = true; }
            self.last = value;
        }
        self.push_tail(value);
    }

    #[inline]
    fn push_tail(&mut self, value: f64) {
        if self.tail_len < TAIL_CAPACITY {
            self.tail[self.tail_len] = value;
            self.tail_len += 1;
        } else {
            self.tail.rotate_left(1);
            self.tail[TAIL_CAPACITY - 1] = value;
        }
    }

    /// Merge a contiguous segment that follows this state.
    pub fn merge(&mut self, next: &Self) {
        if next.rows == 0 { return; }
        if self.rows == 0 { *self = next.clone(); return; }
        let shift = self.rows as f64;
        self.sum_tx += next.sum_tx + shift * next.sum;
        self.sum_t2 += next.sum_t2 + 2.0 * shift * next.sum_t
            + shift * shift * next.finite as f64;
        self.sum_t += next.sum_t + shift * next.finite as f64;
        self.sum += next.sum;
        self.sumsq += next.sumsq;
        self.finite += next.finite;
        self.nonzero += next.nonzero;
        self.rows += next.rows;
        if next.finite > 0 {
            self.min = self.min.min(next.min);
            self.max = self.max.max(next.max);
            if !self.has_first && next.has_first {
                self.first = next.first;
                self.has_first = true;
            }
            self.last = next.last;
        }
        for &value in next.tail[..next.tail_len].iter() { self.push_tail(value); }
    }

    pub fn rows(&self) -> u64 { self.rows }

    pub fn metrics(&self) -> TemporalMetrics {
        if self.finite == 0 {
            return TemporalMetrics {
                mean: f64::NAN, volatility: f64::NAN, slope: 0.0,
                min: f64::NAN, max: f64::NAN, nonzero_count: 0.0,
                current_position: f64::NAN, momentum: f64::NAN,
                current_to_mean: f64::NAN, recent_to_previous: f64::NAN,
            };
        }
        let count = self.finite as f64;
        let mean = self.sum / count;
        let variance = (self.sumsq / count - mean * mean).max(0.0);
        let denominator = count * self.sum_t2 - self.sum_t * self.sum_t;
        let slope = if denominator.abs() > 1.0e-12 {
            (count * self.sum_tx - self.sum_t * self.sum) / denominator
        } else { 0.0 };
        let range = self.max - self.min;
        let current_position = if range.abs() > 1.0e-12 {
            (self.last - self.min) / range
        } else { 0.0 };
        let current_to_mean = if mean.abs() > 1.0e-12 { self.last / mean } else { f64::NAN };
        TemporalMetrics {
            mean, volatility: variance.sqrt(), slope, min: self.min, max: self.max,
            nonzero_count: self.nonzero as f64, current_position,
            momentum: self.last - self.first, current_to_mean,
            recent_to_previous: self.recent_to_previous(),
        }
    }

    fn recent_to_previous(&self) -> f64 {
        let values: Vec<f64> = self.tail[..self.tail_len].iter().copied()
            .filter(|value| value.is_finite()).collect();
        if values.len() < 4 { return f64::NAN; }
        let half = (values.len() / 2).min(6);
        if half == 0 || values.len() < half * 2 { return f64::NAN; }
        let recent = &values[values.len() - half..];
        let previous = &values[values.len() - 2 * half..values.len() - half];
        let recent_mean = recent.iter().sum::<f64>() / half as f64;
        let previous_mean = previous.iter().sum::<f64>() / half as f64;
        if previous_mean.abs() <= 1.0e-12 { f64::NAN } else { recent_mean / previous_mean }
    }
}

#[cfg(test)]
mod tests {
    use super::TemporalState;

    #[test]
    fn merged_segments_match_one_pass_statistics() {
        let values = [10.0, 12.0, 14.0, f64::NAN, 18.0, 20.0, 24.0, 26.0, 30.0,
            32.0, 35.0, 40.0, 44.0, 48.0, 52.0, 56.0];
        let mut full = TemporalState::default();
        for value in values { full.update(value); }
        let mut left = TemporalState::default();
        for value in values[..7].iter().copied() { left.update(value); }
        let mut right = TemporalState::default();
        for value in values[7..].iter().copied() { right.update(value); }
        left.merge(&right);
        let a = full.metrics();
        let b = left.metrics();
        assert_eq!(full.rows(), left.rows());
        assert!((a.mean - b.mean).abs() < 1e-12);
        assert!((a.volatility - b.volatility).abs() < 1e-12);
        assert!((a.slope - b.slope).abs() < 1e-12);
        assert!((a.momentum - b.momentum).abs() < 1e-12);
        assert!((a.recent_to_previous - b.recent_to_previous).abs() < 1e-12);
    }
}
