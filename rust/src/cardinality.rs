use crate::types::{AutoConfig, SemanticRole};

#[derive(Debug, Clone)]
pub struct CardinalityDecision {
    pub accepted: bool,
    pub estimated: usize,
    pub pressure: f64,
}

fn effective_cardinality(role: SemanticRole, unique: usize, cfg: &AutoConfig) -> usize {
    match role {
        SemanticRole::Flag => unique.clamp(1, 2),
        SemanticRole::Status => unique.clamp(1, cfg.status_bins),
        SemanticRole::Recency | SemanticRole::Tenure => unique.clamp(1, cfg.recency_bins),
        SemanticRole::Segment | SemanticRole::Category => unique.clamp(1, cfg.max_cardinality),
        SemanticRole::Identifier => cfg.max_cardinality.saturating_add(1),
        _ => unique.clamp(1, 32),
    }
}

pub fn estimate_cross(
    roles: &[SemanticRole],
    unique_counts: &[usize],
    cfg: &AutoConfig,
) -> CardinalityDecision {
    let mut estimated = 1usize;
    for (&role, &unique) in roles.iter().zip(unique_counts.iter()) {
        estimated = estimated
            .saturating_mul(effective_cardinality(role, unique, cfg))
            .min(cfg.rows.max(1));
    }
    let expected_cell_rows = cfg.rows / estimated.max(1);
    let depth_penalty = 1.0 + 0.15 * roles.len().saturating_sub(2) as f64;
    let pressure = (estimated as f64 / cfg.max_cardinality.max(1) as f64) * depth_penalty;
    CardinalityDecision {
        accepted: estimated <= cfg.max_cardinality && expected_cell_rows >= cfg.min_cell_rows,
        estimated,
        pressure,
    }
}

#[allow(dead_code)]
pub fn estimated_compute_cost(rows: usize, depth: usize, cardinality: usize) -> f64 {
    let row_cost = (rows.max(1) as f64).ln_1p();
    let cardinality_cost = (cardinality.max(1) as f64).log2().max(1.0);
    row_cost * cardinality_cost * (1.0 + 0.2 * depth.saturating_sub(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explosive_cross_is_still_rejected() {
        let cfg = AutoConfig::resolve(100_000, 20);
        let decision = estimate_cross(
            &[
                SemanticRole::Segment,
                SemanticRole::Category,
                SemanticRole::Recency,
            ],
            &[4_000, 4_000, 200],
            &cfg,
        );
        assert!(!decision.accepted);
    }
}
