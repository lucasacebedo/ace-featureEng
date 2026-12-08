use crate::types::{AutoConfig, SemanticRole};

#[derive(Debug, Clone)]
pub struct CardinalityDecision {
    pub accepted: bool,
    pub estimated: usize,
    pub budget: usize,
    pub expected_cell_rows: usize,
    pub pressure: f64,
}

fn effective_cardinality(role: SemanticRole, unique: usize, cfg: &AutoConfig) -> usize {
    match role {
        SemanticRole::Flag => unique.min(2).max(1),
        SemanticRole::Status => unique.min(cfg.status_bins).max(1),
        SemanticRole::Recency | SemanticRole::Tenure => unique.min(cfg.recency_bins).max(1),
        SemanticRole::Segment | SemanticRole::Category => unique.min(cfg.max_cardinality).max(1),
        SemanticRole::Identifier => cfg.max_cardinality.saturating_add(1),
        _ => unique.min(16).max(1),
    }
}

pub fn estimate_cross(
    roles: &[SemanticRole],
    unique_counts: &[usize],
    cfg: &AutoConfig,
) -> CardinalityDecision {
    let mut estimated = 1usize;
    for (&role, &unique) in roles.iter().zip(unique_counts.iter()) {
        let k = effective_cardinality(role, unique, cfg);
        estimated = estimated.saturating_mul(k).min(cfg.rows.max(1));
    }
    let budget = cfg.max_cardinality.min((cfg.rows / cfg.min_cell_rows.max(1)).max(1));
    let expected_cell_rows = if estimated == 0 { 0 } else { cfg.rows / estimated.max(1) };
    let depth_penalty = 1.0 + 0.15 * roles.len().saturating_sub(2) as f64;
    let pressure = (estimated as f64 / budget.max(1) as f64) * depth_penalty;
    CardinalityDecision {
        accepted: estimated <= budget && expected_cell_rows >= cfg.min_cell_rows,
        estimated,
        budget,
        expected_cell_rows,
        pressure,
    }
}

pub fn estimated_compute_cost(rows: usize, depth: usize, cardinality: usize) -> f64 {
    let row_cost = (rows.max(1) as f64).ln_1p();
    let cardinality_cost = (cardinality.max(1) as f64).log2().max(1.0);
    row_cost * cardinality_cost * (1.0 + 0.2 * depth.saturating_sub(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_cardinality_cross_is_rejected() {
        let cfg = AutoConfig::resolve(100_000, 20);
        let d = estimate_cross(
            &[SemanticRole::Segment, SemanticRole::Category, SemanticRole::Recency],
            &[200, 200, 200],
            &cfg,
        );
        assert!(!d.accepted);
    }
}
