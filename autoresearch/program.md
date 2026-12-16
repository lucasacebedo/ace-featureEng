# Autoresearch — risk feature engine

The human owns this file. The agent owns the implementation. The loop runs until the human says stop.

## Goal

Make `ace-featureEng` the feature engine a risk-analytics workload can actually run:

- 1 billion rows
- 500 input variables, including high cardinality
- hundreds of calculated features
- a few minutes of wall time

On this machine that contract is a projected time, not a literal 1-billion-row job. The frozen harness scales a fixed recipe up to 1e9 rows. The keep/discard number is `score` (lower is better): projected seconds for that recipe, divided by the fraction of the required feature catalog that is really emitted and numerically correct.

Missing a required family makes the score worse. A faster kernel that drops families does not win. A wrong formula is a crash: discard it.

## What you can edit

Library code under `src/ace_feature_eng/` and `rust/src/`, plus tests and the docs that describe the contract you changed.

## What you cannot edit

- `autoresearch/harness.py`. It is the ground-truth metric.
- This file, unless the human changes the goal.
- Dependencies in `pyproject.toml` / `Cargo.toml`. Use what is already declared.

## Loop

1. Read `git log` and `autoresearch/results.tsv` before choosing the next idea.
2. Change one thing.
3. Commit it.
4. Run `python autoresearch/harness.py > autoresearch/run.log 2>&1`.
5. Read only the `score:`, `coverage:`, `rows_per_sec:`, `projected_billion_seconds:`, `backend:` and `missing:` lines. If they are absent, the run crashed: inspect the tail, fix a trivial break once, otherwise discard.
6. Append a row to `autoresearch/results.tsv`. Do not commit that file or `run.log`.
7. Keep the commit only when `score` is strictly lower than the best kept score on the same `backend`. Otherwise `git reset --hard` back to that best commit.
8. Do not stop to ask whether to continue.

Simplicity counts. A tiny score win that adds a large special case is not worth keeping. Deleting complexity without making the score worse is worth keeping.

The first run is the untouched baseline.
