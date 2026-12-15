use std::cmp::Ordering;

use crate::cardinality::estimate_cross;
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
                    4.5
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
                priority: if role == SemanticRole::Numeric {
                    2.5
                } else {
                    4.0
                },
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
        if role.is_amount_like() || matches!(role, SemanticRole::Count | SemanticRole::Status) {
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

            let cross_roles = [left, right];
            if base_priority >= 7.5
                && cross_roles.iter().all(|role| {
                    role.is_categorical_like()
                        || matches!(role, SemanticRole::Recency | SemanticRole::Tenure)
                })
            {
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

    candidates.sort_by(|left, right| {
        right
            .priority
            .partial_cmp(&left.priority)
            .unwrap_or(Ordering::Equal)
    });
    candidates.truncate(cfg.max_features);
    candidates
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_numeric_plan_never_loses_primary_shape_transforms_to_missing_flags() {
        let names = (0..500).map(|i| format!("x{i}")).collect::<Vec<_>>();
        let roles = vec![SemanticRole::Numeric; 500];
        let uniques = vec![256usize; 500];
        let config = AutoConfig::resolve(12_000, 500);
        let specs = plan(&names, &roles, &uniques, &config);
        let shape_count = specs
            .iter()
            .filter(|spec| spec.operator == Operator::SignedLog1p)
            .count();
        let missing_count = specs
            .iter()
            .filter(|spec| spec.operator == Operator::MissingFlag)
            .count();
        assert_eq!(shape_count, 500);
        assert_eq!(missing_count, 500);
        assert!(
            specs
                .iter()
                .take(500)
                .all(|spec| spec.operator == Operator::SignedLog1p)
        );
    }
}
