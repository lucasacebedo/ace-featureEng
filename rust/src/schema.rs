use crate::types::SemanticRole;

fn has_any(name: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| name.contains(needle))
}

pub fn infer_role(name: &str, unique_count: usize, is_numeric: bool) -> SemanticRole {
    let n = name.to_ascii_lowercase().replace(['-', '/', '%', '(', ')'], " ");

    if has_any(&n, &["customer id", "account id", "loan id", "contract id", "identifier", " uuid", "_id"]) {
        return SemanticRole::Identifier;
    }
    if has_any(&n, &["segment", "region", "product type", "account type", "debt type", "purpose", "industry"]) {
        return SemanticRole::Segment;
    }
    if has_any(&n, &["flag", "indicator", "known", "confirmed", "yes no", "defaulted", "trace required"]) || unique_count == 2 {
        return SemanticRole::Flag;
    }
    if has_any(&n, &["months on book", "months since account opened", "account age", "years at", "tenure"]) {
        return SemanticRole::Tenure;
    }
    if has_any(&n, &["days since", "months since", "time since", "recency", "since last"]) {
        return SemanticRole::Recency;
    }
    if has_any(&n, &["payment due", "due amount"]) {
        return SemanticRole::PaymentDue;
    }
    if has_any(&n, &["arrears", "past due", "overdue"]) {
        return SemanticRole::Arrears;
    }
    if has_any(&n, &["number of", "number ", "count", "times ", "frequency", "# "]) {
        return SemanticRole::Count;
    }
    if has_any(&n, &["payment", "repayment", "paid"]) {
        return SemanticRole::Payment;
    }
    if has_any(&n, &["credit limit", "current limit", " limit", "facility"]) {
        return SemanticRole::Limit;
    }
    if has_any(&n, &["balance", "exposure", "outstanding"]) {
        return SemanticRole::Balance;
    }
    if has_any(&n, &["amount", "turnover", "income", "debit", "credit", "advance", "value of"]) {
        return SemanticRole::Amount;
    }
    if has_any(&n, &["status", "delinquency", "missed payment", "worst"]) {
        return SemanticRole::Status;
    }
    if has_any(&n, &["ltv", "ratio", "rate", "percent", "utilisation", "utilization"]) {
        return SemanticRole::Rate;
    }
    if has_any(&n, &["score", "grade", "rating"]) {
        return SemanticRole::Score;
    }
    if has_any(&n, &["term", "maturity"]) {
        return SemanticRole::Term;
    }
    if has_any(&n, &["date", "timestamp", "month", "year"]) && !is_numeric {
        return SemanticRole::Date;
    }
    if !is_numeric || (2 < unique_count && unique_count <= 64) {
        return SemanticRole::Category;
    }
    SemanticRole::Numeric
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn risk_names_are_inferred() {
        assert_eq!(infer_role("Current Balance", 10_000, true), SemanticRole::Balance);
        assert_eq!(infer_role("Current Limit", 1_000, true), SemanticRole::Limit);
        assert_eq!(infer_role("Days Since Last Payment", 400, true), SemanticRole::Recency);
        assert_eq!(infer_role("Region", 12, false), SemanticRole::Segment);
        assert_eq!(infer_role("Telephone Number Known", 2, false), SemanticRole::Flag);
    }
}
