//! Bucle de autoresearch, reducido a lo mínimo:
//! proponer un cambio, medirlo y quedarse con él solo si mejora.

use std::fmt::Display;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trial<M> {
    pub round: usize,
    pub metric: M,
    pub kept: bool,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome<C, M> {
    pub winner: C,
    pub metric: M,
    pub trials: Vec<Trial<M>>,
}

pub fn check_rounds(rounds: usize) -> Result<(), String> {
    if rounds > 32 {
        Err("demasiadas rondas (máximo 32)".into())
    } else {
        Ok(())
    }
}

/// `better` decide si la métrica candidata gana a la que ya está guardada.
pub fn keep_winner_loop<C, M, P, E, B>(
    baseline: C,
    baseline_description: impl Into<String>,
    rounds: usize,
    mut propose: P,
    mut evaluate: E,
    mut better: B,
) -> Outcome<C, M>
where
    C: Clone,
    M: Clone,
    P: FnMut(usize, &C) -> (C, String),
    E: FnMut(&C) -> M,
    B: FnMut(&M, &M) -> bool,
{
    let metric = evaluate(&baseline);
    let mut winner = baseline;
    let mut best = metric.clone();
    let mut trials = vec![Trial {
        round: 0,
        metric,
        kept: true,
        description: baseline_description.into(),
    }];

    for round in 1..=rounds {
        let (candidate, description) = propose(round, &winner);
        let metric = evaluate(&candidate);
        let kept = better(&metric, &best);
        if kept {
            winner = candidate;
            best = metric.clone();
        }
        trials.push(Trial {
            round,
            metric,
            kept,
            description,
        });
    }

    Outcome {
        winner,
        metric: best,
        trials,
    }
}

pub fn render_tsv<M: Display>(trials: &[Trial<M>]) -> String {
    let mut out = String::from("round\tmetric\tstatus\tdescription\n");
    for trial in trials {
        let status = if trial.kept { "keep" } else { "discard" };
        let description = trial.description.replace(['\t', '\n', '\r'], " ");
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\n",
            trial.round, trial.metric, status, description
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_improvement_and_discards_regression() {
        let outcome = keep_winner_loop(
            0,
            "base",
            3,
            |round, current| match round {
                1 => (*current + 2, "suma".into()),
                2 => (*current - 4, "resta".into()),
                _ => (*current + 1, "otra".into()),
            },
            |value| *value,
            |candidate, best| candidate > best,
        );

        assert_eq!(outcome.winner, 3);
        assert_eq!(outcome.metric, 3);
        assert!(outcome.trials[1].kept);
        assert!(!outcome.trials[2].kept);
        assert!(outcome.trials[3].kept);
    }

    #[test]
    fn discards_equal_metric() {
        let outcome = keep_winner_loop(
            10,
            "base",
            2,
            |round, current| {
                if round == 1 {
                    (*current, "igual".into())
                } else {
                    (*current - 1, "peor".into())
                }
            },
            |value| *value,
            |candidate, best| candidate > best,
        );

        assert_eq!(outcome.winner, 10);
        assert!(!outcome.trials[1].kept);
        assert!(!outcome.trials[2].kept);
    }

    #[test]
    fn zero_rounds_keeps_baseline() {
        let outcome = keep_winner_loop(
            5,
            "base",
            0,
            |_, current| (*current, "nada".into()),
            |value| *value,
            |candidate, best| candidate > best,
        );

        assert_eq!(outcome.winner, 5);
        assert_eq!(outcome.trials.len(), 1);
        assert!(outcome.trials[0].kept);
    }

    #[test]
    fn render_tsv_marks_keep_and_discard() {
        let outcome = keep_winner_loop(
            1,
            "base",
            1,
            |_, _| (0, "peor".into()),
            |value| *value,
            |candidate, best| candidate > best,
        );
        let tsv = render_tsv(&outcome.trials);
        assert!(tsv.starts_with("round\tmetric\tstatus\tdescription\n"));
        assert!(tsv.contains("0\t1\tkeep\tbase\n"));
        assert!(tsv.contains("1\t0\tdiscard\tpeor\n"));
    }
}
