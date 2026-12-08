use std::cmp::Ordering;

use crate::cardinality::{estimate_cross, estimated_compute_cost};
use crate::types::{AutoConfig, FeatureSpec, Operator, OutputKind, SemanticRole};

fn clean(name: &str) -> String {
    name.to_ascii_lowercase()
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character
            } else {
                '_'
            }
        })
        .collect::<String>()
        .split('_')
        .filter(|part| !part.is_empty())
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

    for (index, role) in roles.iter().copied().enumerate() {
        if matches!(
            role,
            SemanticRole::Amount
                | SemanticRole::Balance
                | SemanticRole::Arrears
                | SemanticRole::Numeric
        ) {
            candidates.push(FeatureSpec {
                name: format!("{}_signed_log1p", clean(&names[index])),
                family: "shape".to_string(),
                operator: Operator::SignedLog1p,
                inputs: vec![index],
                depth: 1,
                estimated_cardinality: unique_counts[index],
                output_kind: OutputKind::Numeric,
                priority: if role == SemanticRole::Numeric {
                    3.2
                } else {
                    5.0
                },
            });
        }
        if matches!(
            role,
            SemanticRole::Amount
                | SemanticRole::Balance
                | SemanticRole::Payment
                | SemanticRole::Arrears
                | SemanticRole::Recency
                | SemanticRole::Count
                | SemanticRole::Status
                | SemanticRole::Numeric
        ) {
            candidates.push(FeatureSpec {
                name: format!("{}_missing", clean(&names[index])),
                family: "missingness".to_string(),
                operator: Operator::MissingFlag,
                inputs: vec![index],
                depth: 1,
                estimated_cardinality: 2,
                output_kind: OutputKind::Flag,
                priority: 4.0,
            });
        }
        if matches!(role, SemanticRole::Recency | SemanticRole::Tenure) {
            candidates.push(FeatureSpec {
                name: format!("{}_bucket", clean(&names[index])),
                family: "recency".to_string(),
                operator: Operator::RecencyBucket,
                inputs: vec![index],
                depth: 1,
                estimated_cardinality: cfg.recency_bins,
                output_kind: OutputKind::CategoryCode,
                priority: 7.0,
            });
        }
        if role == SemanticRole::Status {
            candidates.push(FeatureSpec {
                name: format!("{}_severity", clean(&names[index])),
                family: "delinquency".to_string(),
                operator: Operator::SeverityBucket,
                inputs: vec![index],
                depth: 1,
                estimated_cardinality: cfg.status_bins,
                output_kind: OutputKind::CategoryCode,
                priority: 8.0,
            });
        }
        if role.is_amount_like()
            || matches!(
                role,
                SemanticRole::Count | SemanticRole::Status | SemanticRole::Numeric
            )
        {
            candidates.push(FeatureSpec {
                name: format!("{}_positive", clean(&names[index])),
                family: "flags".to_string(),
                operator: Operator::PositiveFlag,
                inputs: vec![index],
                depth: 1,
                estimated_cardinality: 2,
                output_kind: OutputKind::Flag,
                priority: if role == SemanticRole::Numeric {
                    2.8
                } else {
                    3.0
                },
            });
        }
    }

    for left_index in 0..names.len() {
        for right_index in (left_index + 1)..names.len() {
            let left = roles[left_index];
            let right = roles[right_index];
            let base_priority = pair_priority(left, right);

            if ratio_allowed(left, right) || ratio_allowed(right, left) {
                let (numerator, denominator) = if ratio_allowed(left, right) {
                    (left_index, right_index)
                } else {
                    (right_index, left_index)
                };
                candidates.push(FeatureSpec {
                    name: format!(
                        "{}_over_{}",
                        clean(&names[numerator]),
                        clean(&names[denominator])
                    ),
                    family: "ratios".to_string(),
                    operator: Operator::SafeRatio,
                    inputs: vec![numerator, denominator],
                    depth: 2,
                    estimated_cardinality: unique_counts[numerator].min(unique_counts[denominator]),
                    output_kind: OutputKind::Numeric,
                    priority: base_priority + 1.0,
                });
                candidates.push(FeatureSpec {
                    name: format!(
                        "{}_minus_{}",
                        clean(&names[numerator]),
                        clean(&names[denominator])
                    ),
                    family: "deltas".to_string(),
                    operator: Operator::Difference,
                    inputs: vec![numerator, denominator],
                    depth: 2,
                    estimated_cardinality: unique_counts[numerator]
                        .saturating_add(unique_counts[denominator]),
                    output_kind: OutputKind::Numeric,
                    priority: base_priority,
                });
            }

            let cross_roles = [left, right];
            if cross_roles.iter().all(|role| {
                role.is_categorical_like()
                    || matches!(role, SemanticRole::Recency | SemanticRole::Tenure)
            }) {
                let decision = estimate_cross(
                    &cross_roles,
                    &[unique_counts[left_index], unique_counts[right_index]],
                    cfg,
                );
                if decision.accepted {
                    candidates.push(FeatureSpec {
                        name: format!(
                            "{}_x_{}",
                            clean(&names[left_index]),
                            clean(&names[right_index])
                        ),
                        family: "controlled_cross".to_string(),
                        operator: Operator::CrossHash,
                        inputs: vec![left_index, right_index],
                        depth: 2,
                        estimated_cardinality: decision.estimated,
                        output_kind: OutputKind::CategoryCode,
                        priority: base_priority - decision.pressure,
                    });
                }
            }

            if left == SemanticRole::Numeric && right == SemanticRole::Numeric {
                let token = (left_index as u64).wrapping_mul(1_315_423_911)
                    + (right_index as u64).wrapping_mul(2_654_435_761);
                let spread = (token & 1023) as f64 / 1023.0;
                let priority = 3.0 + 0.15 * spread;
                let (name, family, operator, estimated_cardinality) = match token % 3 {
                    0 => (
                        format!(
                            "{}_minus_{}",
                            clean(&names[left_index]),
                            clean(&names[right_index])
                        ),
                        "generic_delta".to_string(),
                        Operator::Difference,
                        unique_counts[left_index]
                            .saturating_add(unique_counts[right_index])
                            .min(cfg.rows.max(1)),
                    ),
                    1 => (
                        format!(
                            "{}_over_{}",
                            clean(&names[left_index]),
                            clean(&names[right_index])
                        ),
                        "generic_ratio".to_string(),
                        Operator::SafeRatio,
                        unique_counts[left_index].min(unique_counts[right_index]),
                    ),
                    _ => (
                        format!(
                            "{}_times_{}",
                            clean(&names[left_index]),
                            clean(&names[right_index])
                        ),
                        "generic_product".to_string(),
                        Operator::Product,
                        unique_counts[left_index]
                            .saturating_mul(unique_counts[right_index])
                            .min(cfg.rows.max(1)),
                    ),
                };
                candidates.push(FeatureSpec {
                    name,
                    family,
                    operator,
                    inputs: vec![left_index, right_index],
                    depth: 2,
                    estimated_cardinality,
                    output_kind: OutputKind::Numeric,
                    priority,
                });
            }

            let amount_flag_pair = (left == SemanticRole::Flag && right.is_amount_like())
                || (right == SemanticRole::Flag && left.is_amount_like());
            if amount_flag_pair {
                candidates.push(FeatureSpec {
                    name: format!(
                        "{}_times_{}",
                        clean(&names[left_index]),
                        clean(&names[right_index])
                    ),
                    family: "amount_flag".to_string(),
                    operator: Operator::Product,
                    inputs: vec![left_index, right_index],
                    depth: 2,
                    estimated_cardinality: unique_counts[left_index]
                        .saturating_mul(unique_counts[right_index])
                        .min(cfg.rows.max(1)),
                    output_kind: OutputKind::Numeric,
                    priority: 7.5,
                });
            }
        }
    }

    let amounts: Vec<_> = roles
        .iter()
        .enumerate()
        .filter(|(_, role)| role.is_amount_like())
        .map(|(index, _)| index)
        .collect();
    let flags: Vec<_> = roles
        .iter()
        .enumerate()
        .filter(|(_, role)| **role == SemanticRole::Flag)
        .map(|(index, _)| index)
        .collect();
    let recencies: Vec<_> = roles
        .iter()
        .enumerate()
        .filter(|(_, role)| matches!(**role, SemanticRole::Recency | SemanticRole::Tenure))
        .map(|(index, _)| index)
        .collect();
    let segments: Vec<_> = roles
        .iter()
        .enumerate()
        .filter(|(_, role)| **role == SemanticRole::Segment)
        .map(|(index, _)| index)
        .collect();

    'outer: for &amount in amounts.iter().take(cfg.beam_width.min(8)) {
        for &flag in flags.iter().take(4) {
            for &recency in recencies.iter().take(4) {
                for &segment in segments.iter().take(4) {
                    let cross_roles = [
                        SemanticRole::Category,
                        roles[flag],
                        roles[recency],
                        roles[segment],
                    ];
                    let decision = estimate_cross(
                        &cross_roles,
                        &[
                            4,
                            unique_counts[flag].min(2),
                            4,
                            unique_counts[segment].min(8),
                        ],
                        cfg,
                    );
                    if decision.accepted {
                        candidates.push(FeatureSpec {
                            name: format!(
                                "{}_x_{}_x_{}_x_{}",
                                clean(&names[amount]),
                                clean(&names[flag]),
                                clean(&names[recency]),
                                clean(&names[segment])
                            ),
                            family: "risk_composite".to_string(),
                            operator: Operator::CrossHash,
                            inputs: vec![amount, flag, recency, segment],
                            depth: 4,
                            estimated_cardinality: decision.estimated,
                            output_kind: OutputKind::CategoryCode,
                            priority: 9.0
                                - decision.pressure
                                - 0.05 * estimated_compute_cost(cfg.rows, 4, decision.estimated),
                        });
                    }
                    if candidates.len() >= cfg.max_features.saturating_mul(4) {
                        break 'outer;
                    }
                }
            }
        }
    }

    candidates.sort_by(|left, right| {
        right
            .priority
            .partial_cmp(&left.priority)
            .unwrap_or(Ordering::Equal)
    });
    candidates.truncate(cfg.max_features);
    candidates
}
