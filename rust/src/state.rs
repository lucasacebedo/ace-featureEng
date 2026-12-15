//! Mergeable sufficient statistics for billion-scale discovery.
//!
//! The state is deliberately algebraic: every batch can be summarized
//! independently and states can be merged without retaining raw observations.
//! This is the foundation for distributed / incremental feature discovery.

use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct NumericSketch {
    pub observed: u64,
    pub missing: u64,
    pub nonzero: u64,
    pub sum: f64,
    pub sum_sq: f64,
    pub min: f64,
    pub max: f64,
}

impl Default for NumericSketch {
    fn default() -> Self {
        Self {
            observed: 0,
            missing: 0,
            nonzero: 0,
            sum: 0.0,
            sum_sq: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }
}

impl NumericSketch {
    #[inline]
    pub fn update(&mut self, value: f64) {
        if !value.is_finite() {
            self.missing += 1;
            return;
        }
        self.observed += 1;
        self.nonzero += u64::from(value != 0.0);
        self.sum += value;
        self.sum_sq += value * value;
        self.min = self.min.min(value);
        self.max = self.max.max(value);
    }

    #[inline]
    pub fn merge(&mut self, other: &Self) {
        self.observed += other.observed;
        self.missing += other.missing;
        self.nonzero += other.nonzero;
        self.sum += other.sum;
        self.sum_sq += other.sum_sq;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    pub fn mean(&self) -> f64 {
        if self.observed == 0 {
            f64::NAN
        } else {
            self.sum / self.observed as f64
        }
    }

    pub fn variance(&self) -> f64 {
        if self.observed == 0 {
            return f64::NAN;
        }
        let mean = self.mean();
        (self.sum_sq / self.observed as f64 - mean * mean).max(0.0)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct MatrixSketch {
    pub rows: usize,
    pub columns: usize,
    pub stats: Vec<NumericSketch>,
}

pub fn summarize(data: &[f64], rows: usize, cols: usize) -> MatrixSketch {
    if rows == 0 || cols == 0 {
        return MatrixSketch {
            rows,
            columns: cols,
            stats: vec![NumericSketch::default(); cols],
        };
    }
    assert_eq!(data.len(), rows * cols);

    // Each Rayon worker scans contiguous rows and owns a tiny cols-wide state.
    // The reduce is associative, so no raw row is copied or retained.
    let stats = data
        .par_chunks(cols)
        .fold(
            || vec![NumericSketch::default(); cols],
            |mut local, row| {
                for (column, &value) in row.iter().enumerate() {
                    local[column].update(value);
                }
                local
            },
        )
        .reduce(
            || vec![NumericSketch::default(); cols],
            |mut left, right| {
                for (target, source) in left.iter_mut().zip(&right) {
                    target.merge(source);
                }
                left
            },
        );

    MatrixSketch {
        rows,
        columns: cols,
        stats,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merged_sketch_matches_single_pass() {
        let data = [
            1.0,
            10.0,
            2.0,
            f64::NAN,
            3.0,
            30.0,
            4.0,
            40.0,
        ];
        let full = summarize(&data, 4, 2);
        let first = summarize(&data[..4], 2, 2);
        let second = summarize(&data[4..], 2, 2);

        let mut merged = first.stats.clone();
        for (target, source) in merged.iter_mut().zip(&second.stats) {
            target.merge(source);
        }
        for (left, right) in merged.iter().zip(&full.stats) {
            assert_eq!(left.observed, right.observed);
            assert_eq!(left.missing, right.missing);
            assert_eq!(left.sum, right.sum);
            assert_eq!(left.sum_sq, right.sum_sq);
            assert_eq!(left.min, right.min);
            assert_eq!(left.max, right.max);
        }
    }
}
