use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticRole {
    Amount,
    Balance,
    Limit,
    Payment,
    PaymentDue,
    Arrears,
    Recency,
    Tenure,
    Count,
    Status,
    Segment,
    Flag,
    Rate,
    Score,
    Term,
    Category,
    Date,
    Identifier,
    Numeric,
}

impl SemanticRole {
    pub fn parse(value: &str) -> Self {
        match value.to_ascii_lowercase().as_str() {
            "amount" => Self::Amount,
            "balance" => Self::Balance,
            "limit" => Self::Limit,
            "payment" => Self::Payment,
            "payment_due" => Self::PaymentDue,
            "arrears" => Self::Arrears,
            "recency" => Self::Recency,
            "tenure" => Self::Tenure,
            "count" => Self::Count,
            "status" => Self::Status,
            "segment" => Self::Segment,
            "flag" => Self::Flag,
            "rate" => Self::Rate,
            "score" => Self::Score,
            "term" => Self::Term,
            "category" => Self::Category,
            "date" => Self::Date,
            "identifier" => Self::Identifier,
            _ => Self::Numeric,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Amount => "amount",
            Self::Balance => "balance",
            Self::Limit => "limit",
            Self::Payment => "payment",
            Self::PaymentDue => "payment_due",
            Self::Arrears => "arrears",
            Self::Recency => "recency",
            Self::Tenure => "tenure",
            Self::Count => "count",
            Self::Status => "status",
            Self::Segment => "segment",
            Self::Flag => "flag",
            Self::Rate => "rate",
            Self::Score => "score",
            Self::Term => "term",
            Self::Category => "category",
            Self::Date => "date",
            Self::Identifier => "identifier",
            Self::Numeric => "numeric",
        }
    }

    pub fn is_categorical_like(self) -> bool {
        matches!(
            self,
            Self::Segment | Self::Flag | Self::Status | Self::Category
        )
    }

    pub fn is_amount_like(self) -> bool {
        matches!(
            self,
            Self::Amount
                | Self::Balance
                | Self::Limit
                | Self::Payment
                | Self::PaymentDue
                | Self::Arrears
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputKind {
    Numeric,
    CategoryCode,
    Flag,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Operator {
    Identity,
    SafeRatio,
    Difference,
    Product,
    Mean,
    Sum,
    Minimum,
    Maximum,
    NonzeroCount,
    SumRatio,
    CountEqualOne,
    CountGeOne,
    CountGeTwo,
    CountGeThree,
    FirstPaymentDefault,
    SignedLog1p,
    PositiveFlag,
    MissingFlag,
    RecencyBucket,
    SeverityBucket,
    CrossHash,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureSpec {
    pub name: String,
    pub family: String,
    pub operator: Operator,
    pub inputs: Vec<usize>,
    pub depth: usize,
    pub estimated_cardinality: usize,
    pub output_kind: OutputKind,
    pub priority: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoConfig {
    pub rows: usize,
    pub cols: usize,
    pub max_depth: usize,
    pub max_features: usize,
    pub beam_width: usize,
    pub max_cardinality: usize,
    pub min_cell_rows: usize,
    pub recency_bins: usize,
    pub status_bins: usize,
    pub gpu_min_cells: usize,
}

impl AutoConfig {
    pub fn resolve(rows: usize, cols: usize) -> Self {
        let scale = (cols.max(1) as f64).sqrt().ceil() as usize;
        // Generic wide tables need enough planning breadth to give every
        // variable at least its primary unary transform before secondary
        // diagnostics such as missingness consume the candidate budget.
        let breadth_floor = cols.saturating_mul(2).min(4_096);
        let max_features = (96 + 16 * scale)
            .max(breadth_floor)
            .clamp(128, 4_096);
        let beam_width = (24 + 4 * scale).clamp(32, 128);
        let min_cell_rows = ((rows as f64 * 0.0002).ceil() as usize).clamp(10, 250);
        let support_cap = if rows == 0 {
            64
        } else {
            (rows / min_cell_rows.max(1)).max(64)
        };
        let max_cardinality = support_cap.clamp(128, 4_096);
        Self {
            rows,
            cols,
            max_depth: 4,
            max_features,
            beam_width,
            max_cardinality,
            min_cell_rows,
            recency_bins: 8,
            status_bins: 6,
            gpu_min_cells: 20_000_000,
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_tables_budget_primary_transforms_for_every_column() {
        let config = AutoConfig::resolve(12_000, 500);
        assert!(config.max_features >= 1_000);
        assert!(config.max_features <= 4_096);
    }
}
