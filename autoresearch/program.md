# Autoresearch — business feature catalog

The human owns this file. The agent owns the implementation. The loop runs until the human says stop.

## Goal

The human retargeted the loop again. Two things at once:

- materialize the full business catalog below, not a smaller one
- go for 1000× against the current column-at-a-time pandas style on that same catalog

Workload, on this machine:

- 1e9 rows (mil millones), projected from 100_000
- 500 input columns
- every required business feature plus the 13 temporal metrics on 40 monthly series
- speedup target: 1000× versus the frozen pandas baseline in the harness

`score` is the projected seconds of the Rust business kernel. Lower is better. A missing business feature or a missing temporal metric crashes the run. Do not remove families, metrics, or input columns to make the number smaller.

The temporal kernel is a regression gate. Its projected seconds must stay at or under 1100. That is the kept 995-second run plus noise. A business speedup that blows the temporal gate is discarded.

A wrong formula is a crash: discard it.

The 1000× target is against pandas, not against a claim that the arithmetic can outrun memory. The harness prints the measured speedup. The keep rule is still the business score, with the catalog intact.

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
5. Read only the `score:`, `coverage:`, `speedup_vs_pandas:`, `temporal_projected_seconds:`, `business_features:`, `backend:` and `missing:` lines. If they are absent, the run crashed: inspect the tail, fix a trivial break once, otherwise discard.
6. Append a row to `autoresearch/results.tsv`. Do not commit that file or `run.log`.
7. Keep the commit only when the catalog is complete, the temporal gate passes, and `score` is strictly lower than the best kept score. Otherwise `git reset --hard` back to that best commit. The first complete run becomes the baseline.
8. Do not stop to ask whether to continue.

Simplicity counts. A tiny score win that adds a large special case is not worth keeping. Deleting complexity without making the score worse is worth keeping.

The first run is the untouched baseline of this retarget.
