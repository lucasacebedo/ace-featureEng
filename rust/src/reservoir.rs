//! Deterministic mergeable priority reservoir for nonlinear feature research.
//!
//! The reservoir stores only K projected rows, selected by a stable 64-bit
//! priority hash. Independent partition reservoirs merge by retaining the K
//! smallest priorities, which is equivalent to applying the same priority rule
//! to their union. Values are stored as f32 to bound research-state memory.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HeapEntry {
    priority: u64,
    slot: usize,
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| self.slot.cmp(&other.slot))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn next_random(state: &mut u64) -> u64 {
    *state = splitmix64(*state);
    *state
}

fn uniform_below(state: &mut u64, upper: u64) -> u64 {
    debug_assert!(upper > 0);
    // Rejection removes modulo bias. For the <=1B row ranges targeted here,
    // rejection is extremely rare.
    let zone = u64::MAX - (u64::MAX % upper);
    loop {
        let value = next_random(state);
        if value < zone {
            return value % upper;
        }
    }
}

/// Floyd's exact sampling-without-replacement algorithm.
///
/// Generates K unique row ordinals from [0, rows) in O(K) expected time and
/// O(K) memory. This is the preferred path when the data source can push a
/// row-id/key predicate instead of forcing a full stream scan.
pub fn uniform_sample_indices(rows: u64, capacity: usize, seed: u64) -> Vec<u64> {
    if rows == 0 || capacity == 0 {
        return Vec::new();
    }
    let take = capacity.min(rows as usize);
    let start = rows - take as u64;
    let mut selected = HashSet::with_capacity(take.saturating_mul(2));
    let mut state = seed;

    for j in start..rows {
        let candidate = uniform_below(&mut state, j + 1);
        if !selected.insert(candidate) {
            selected.insert(j);
        }
    }

    let mut output = selected.into_iter().collect::<Vec<_>>();
    output.sort_unstable();
    output
}

#[derive(Clone, Debug)]
pub struct PriorityReservoir {#[derive(Clone, Debug)]
pub struct PriorityReservoir {
    pub capacity: usize,
    pub columns: usize,
    pub priorities: Vec<u64>,
    pub values: Vec<f32>,
    heap: BinaryHeap<HeapEntry>,
}

#[inline]
fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

impl PriorityReservoir {
    pub fn new(capacity: usize, columns: usize) -> Self {
        Self {
            capacity,
            columns,
            priorities: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity.saturating_mul(columns)),
            heap: BinaryHeap::with_capacity(capacity),
        }
    }

    pub fn len(&self) -> usize {
        self.priorities.len()
    }

    #[inline]
    fn row_range(&self, slot: usize) -> std::ops::Range<usize> {
        let start = slot * self.columns;
        start..start + self.columns
    }

    #[inline]
    pub fn would_accept(&self, priority: u64) -> bool {
        if self.capacity == 0 {
            return false;
        }
        if self.len() < self.capacity {
            return true;
        }
        self.heap
            .peek()
            .is_some_and(|worst| priority < worst.priority)
    }

    pub fn consider(&mut self, priority: u64, row: &[f32]) {
        if self.capacity == 0 || row.len() != self.columns {
            return;
        }

        if self.len() < self.capacity {
            let slot = self.len();
            self.priorities.push(priority);
            self.values.extend_from_slice(row);
            self.heap.push(HeapEntry { priority, slot });
            return;
        }

        let Some(worst) = self.heap.peek().copied() else {
            return;
        };
        if priority >= worst.priority {
            return;
        }

        self.heap.pop();
        let slot = worst.slot;
        self.priorities[slot] = priority;
        let range = self.row_range(slot);
        self.values[range].copy_from_slice(row);
        self.heap.push(HeapEntry { priority, slot });
    }

    pub fn sort_by_priority(&mut self) {
        let mut order = (0..self.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&slot| self.priorities[slot]);

        let priorities = order
            .iter()
            .map(|&slot| self.priorities[slot])
            .collect::<Vec<_>>();
        let mut values = Vec::with_capacity(self.values.len());
        for &slot in &order {
            values.extend_from_slice(&self.values[self.row_range(slot)]);
        }
        self.priorities = priorities;
        self.values = values;
        self.heap.clear();
        for (slot, &priority) in self.priorities.iter().enumerate() {
            self.heap.push(HeapEntry { priority, slot });
        }
    }
}

pub fn from_matrix(
    data: &[f64],
    rows: usize,
    cols: usize,
    capacity: usize,
    row_offset: u64,
    seed: u64,
) -> PriorityReservoir {
    assert_eq!(data.len(), rows.saturating_mul(cols));
    let mut reservoir = PriorityReservoir::new(capacity.min(rows), cols);
    let mut row_buffer = vec![0.0_f32; cols];

    for row in 0..rows {
        let global_row = row_offset.wrapping_add(row as u64);
        let priority = splitmix64(global_row ^ seed);
        if reservoir.would_accept(priority) {
            let start = row * cols;
            for column in 0..cols {
                row_buffer[column] = data[start + column] as f32;
            }
            reservoir.consider(priority, &row_buffer);
        }
    }

    reservoir.sort_by_priority();
    reservoir
}

pub fn merge(
    left_priorities: &[u64],
    left_values: &[f32],
    right_priorities: &[u64],
    right_values: &[f32],
    columns: usize,
    capacity: usize,
) -> Result<PriorityReservoir, String> {
    if columns == 0 {
        return Err("reservoir columns must be positive".to_string());
    }
    if left_values.len() != left_priorities.len().saturating_mul(columns)
        || right_values.len() != right_priorities.len().saturating_mul(columns)
    {
        return Err("reservoir priorities and values have incompatible shapes".to_string());
    }

    let mut output = PriorityReservoir::new(capacity, columns);
    for (priorities, values) in [
        (left_priorities, left_values),
        (right_priorities, right_values),
    ] {
        for (row, &priority) in priorities.iter().enumerate() {
            let start = row * columns;
            output.consider(priority, &values[start..start + columns]);
        }
    }
    output.sort_by_priority();
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::{from_matrix, merge};

    #[test]
    fn floyd_sample_is_unique_bounded_and_deterministic() {
        let first = super::uniform_sample_indices(1_000_000_000, 16_384, 20261215);
        let second = super::uniform_sample_indices(1_000_000_000, 16_384, 20261215);
        assert_eq!(first, second);
        assert_eq!(first.len(), 16_384);
        assert!(first.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(first.iter().all(|&index| index < 1_000_000_000));
    }

    #[test]
    fn partition_merge_matches_union_priority_selection() {
        let rows = 100;
        let cols = 3;
        let data = (0..rows * cols)
            .map(|value| value as f64)
            .collect::<Vec<_>>();

        let full = from_matrix(&data, rows, cols, 12, 0, 7);
        let left = from_matrix(&data[..50 * cols], 50, cols, 12, 0, 7);
        let right = from_matrix(&data[50 * cols..], 50, cols, 12, 50, 7);
        let merged = merge(
            &left.priorities,
            &left.values,
            &right.priorities,
            &right.values,
            cols,
            12,
        )
        .expect("reservoirs should merge");

        assert_eq!(merged.priorities, full.priorities);
        assert_eq!(merged.values, full.values);
    }

    #[test]
    fn state_size_is_bounded_by_capacity() {
        let rows = 10_000;
        let cols = 4;
        let data = vec![1.0; rows * cols];
        let reservoir = from_matrix(&data, rows, cols, 64, 0, 11);
        assert_eq!(reservoir.priorities.len(), 64);
        assert_eq!(reservoir.values.len(), 64 * cols);
    }
}
