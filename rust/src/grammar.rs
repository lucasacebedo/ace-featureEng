use std::cmp::Ordering;

use crate::cardinality::{estimate_cross, estimated_compute_cost};
use crate::types::{AutoConfig, FeatureSpec, Operator, OutputKind, SemanticRole};

fn clean(name: &str) -> String {
    name.to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect::<String>()
        .split('_')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("_")
}

fn pair_priority(left: SemanticRole, right: SemanticRole) -> f64 {
    use SemanticRole::*;
    match (left, right) {
        (Balance, Limit) | (Limit, Balance) => 10.0,
        (Payment, Balance) | (Balance, Payment) => 9.5,
        (Payment, PaymentDue) | (PaymentDue, Payment) => 9.5,
        (Arrears, Balance) | (Balance, Arrears) => 9.0,
        (Amount, Balance) | (Balance, Amount) => 8.0,
        (Recency, Status) | (Status, Recency) => 8.5,
        (Count, Recency) | (Recency, Count) => 8.0,
        (Segment, Status) | (Status, Segment) => 8.5,
        (Segment, Recency) | (Recency, Segment) => 8.0,
        (Segment, Flag) | (Flag, Segment) => 7.5,
        (Flag, Amount) | (Amount, Flag) => 7.5,
        _ => 1.0,
    }
}

fn ratio_allowed(left: SemanticRole, right: SemanticRole) -> bool {
    use SemanticRole::*;
    matches!(
        (left, right),
        (Balance, Limit)
            | (Balance, Balance)
            | (Payment, Balance)
            | (Payment, PaymentDue)
            | (Arrears, Balance)
            | (Amount, Balance)
            | (Amount, Amount)
            | (Count, Count)
            | (Rate, Rate)
    )
}

pub fn plan(
    names: &[String],
    roles: &[SemanticRole],
    unique_counts: &[usize],
    cfg: &AutoConfig,
) -> Vec<FeatureSpec> {
    let mut candidates = Vec::new();

    for (i, role) in roles.iter().copied().enumerate() {
        if matches!(role, SemanticRole::Amount | SemanticRole::Balance | SemanticRole::Arrears) {
            candidates.push(FeatureSpec {
                name: format!("{}_signed_log1p", clean(&names[i])),
                family: "shape".to_string(),
                operator: Operator::SignedLog1p,
                inputs: vec![i],
                depth: 1,
                estimated_cardinality: unique_counts[i],
                output_kind: OutputKind::Numeric,
                priority: 5.0,
            });
        }
        if matches!(role, SemanticRole::Amount | SemanticRole::Balance | SemanticRole::Payment | SemanticRole::Arrears | SemanticRole::Recency | SemanticRole::Count) {
            candidates.push(FeatureSpec {
                name: format!("{}_missing", clean(&names[i])),
                family: "missingness".to_string(),
                operator: Operator::MissingFlag,
                inputs: vec![i],
                depth: 1,
                estimated_cardinality: 2,
                output_kind: OutputKind::Flag,
                priority: 4.0,
            });
        }
        if role == SemanticRole::Recency || role == SemanticRole::Tenure {
            candidates.push(FeatureSpec {
                name: format!("{}_bucket", clean(&names[i])),
                family: "recency".to_string(),
                operator: Operator::RecencyBucket,
                inputs: vec![i],
                depth: 1,
                estimated_cardinality: cfg.recency_bins,
                output_kind: OutputKind::CategoryCode,
                priority: 7.0,
            });
        }
        if role == SemanticRole::Status {
            candidates.push(FeatureSpec {
                name: format!("{}_severity", clean(&names[i])),
                family: "delinquency".to_string(),
                operator: Operator::SeverityBucket,
                inputs: vec![i],
                depth: 1,
                estimated_cardinality: cfg.status_bins,
                output_kind: OutputKind::CategoryCode,
                priority: 8.0,
            });
        }
        if role.is_amount_like() || matches!(role, SemanticRole::Count | SemanticRole::Status) {
            candidates.push(FeatureSpec {
                name: format!("{}_positive", clean(&names[i])),
                family: "flags".to_string(),
                operator: Operator::PositiveFlag,
                inputs: vec![i],
                depth: 1,
                estimated_cardinality: 2,
                output_kind: OutputKind::Flag,
                priority: 3.0,
            });
        }
    }

    for i in 0..names.len() {
        for j in (i + 1)..names.len() {
            let left = roles[i];
            let right = roles[j];
            let base_priority = pair_priority(left, right);
            if ratio_allowed(left, right) || ratio_allowed(right, left) {
                let (num, den) = if ratio_allowed(left, right) { (i, j) } else { (j, i) };
                candidates.push(FeatureSpec {
                    name: format!("{}_over_{}", clean(&names[num]), clean(&names[den])),
                    family: "ratios".to_string(),
                    operator: Operator::SafeRatio,
                    inputs: vec![num, den],
                    depth: 2,
                    estimated_cardinality: unique_counts[num].min(unique_counts[den]),
                    output_kind: OutputKind::Numeric,
                    priority: base_priority + 1.0,
                });
                candidates.push(FeatureSpec {
                    name: format!("{}_minus_{}", clean(&names[num]), clean(&names[den])),
                    family: "deltas".to_string(),
                    operator: Operator::Difference,
                    inputs: vec![num, den],
                    depth: 2,
                    estimated_cardinality: unique_counts[num].saturating_add(unique_counts[den]),
                    output_kind: OutputKind::Numeric,
                    priority: base_priority,
                });
            }

            let cross_roles = [left, right];
            if cross_roles.iter().all(|role| role.is_categorical_like() || matches!(role, SemanticRole::Recency | SemanticRole::Tenure)) {
                let d = estimate_cross(&cross_roles, &[unique_counts[i], unique_counts[j]], cfg);
                if d.accepted {
                    candidates.push(FeatureSpec {
                        name: format!("{}_x_{}", clean(&names[i]), clean(&names[j])),
                        family: "controlled_cross".to_string(),
                        operator: Operator::CrossHash,
                        inputs: vec![i, j],
                        depth: 2,
                        estimated_cardinality: d.estimated,
                        output_kind: OutputKind::CategoryCode,
                        priority: base_priority - d.pressure,
                    });
                }
            }

            if matches!(left, SemanticRole::Flag) && right.is_amount_like()
                || matches!(right, SemanticRole::Flag) && left.is_amount_like()
            {
                candidates.push(FeatureSpec {
                    name: format!("{}_times_{}", clean(&names[i]), clean(&names[j])),
                    family: "amount_flag".to_string(),
                    operator: Operator::Product,
                    inputs: vec![i, j],
                    depth: 2,
                    estimated_cardinality: unique_counts[i].saturating_mul(unique_counts[j]).min(cfg.rows.max(1)),
                    output_kind: OutputKind::Numeric,
                    priority: 7.5,
                });
            }
        }
    }

    let amounts: Vec<_> = roles.iter().enumerate().filter(|(_, r)| r.is_amount_like()).map(|(i, _)| i).collect();
    let flags: Vec<_> = roles.iter().enumerate().filter(|(_, r)| **r == SemanticRole::Flag).map(|(i, _)| i).collect();
    let recencies: Vec<_> = roles.iter().enumerate().filter(|(_, r)| matches!(**r, SemanticRole::Recency | SemanticRole::Tenure)).map(|(i, _)| i).collect();
    let segments: Vec<_> = roles.iter().enumerate().filter(|(_, r)| **r == SemanticRole::Segment).map(|(i, _)| i).collect();

    'outer: for &a in amounts.iter().take(cfg.beam_width.min(8)) {
        for &f in flags.iter().take(4) {
            for &r in recencies.iter().take(4) {
                for &s in segments.iter().take(4) {
                    let cross_roles = [SemanticRole::Category, roles[f], roles[r], roles[s]];
                    let d = estimate_cross(
                        &cross_roles,
                        &[4, unique_counts[f].min(2), 4, unique_counts[s].min(8)],
                        cfg,
                    );
                    if d.accepted {
                        candidates.push(FeatureSpec {
                            name: format!("{}_x_{}_x_{}_x_{}", clean(&names[a]), clean(&names[f]), clean(&names[r]), clean(&names[s])),
                            family: "risk_composite".to_string(),
                            operator: Operator::CrossHash,
                            inputs: vec![a, f, r, s],
                            depth: 4,
                            estimated_cardinality: d.estimated,
                            output_kind: OutputKind::CategoryCode,
                            priority: 9.0 - d.pressure - 0.05 * estimated_compute_cost(cfg.rows, 4, d.estimated),
                        });
                    }
                    if candidates.len() >= cfg.max_features.saturating_mul(4) {
                        break 'outer;
                    }
                }
            }
        }
    }

    candidates.sort_by(|a, b| b.priority.partial_cmp(&a.priority).unwrap_or(Ordering::Equal));
    candidates.truncate(cfg.max_features);
    candidates
}
