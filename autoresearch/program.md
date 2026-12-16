# Autoresearch — risk feature engine

The human owns this file. The agent owns the implementation. The loop runs until the human says stop.

## Goal

The human retargeted the loop: make the Rust kernel able to carry more calculations, not fewer.

Workload, projected from the frozen harness to this machine:

- 1e9 rows (mil millones)
- 500 input columns in every row
- hundreds of calculated outputs (the harness requires the full temporal catalog, 13 metrics per monthly series)
- wall time at or under 300 seconds

`score` is the projected seconds. Lower is better. The catalog is a gate: a run that drops a required metric crashes and is discarded. Do not remove families, metrics, or input columns to make the number smaller. Speed has to come from a better Rust execution of the same work.

A wrong formula is a crash: discard it.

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
7. Keep the commit only when the catalog is complete and `score` is strictly lower than the best kept complete score. Otherwise `git reset --hard` back to that best commit. The first complete run becomes the baseline.
8. Do not stop to ask whether to continue.

Simplicity counts. A tiny score win that adds a large special case is not worth keeping. Deleting complexity without making the score worse is worth keeping.

The first run is the untouched baseline.
