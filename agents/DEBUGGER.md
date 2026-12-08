# Debugger agent

Purpose: run the available Python and Rust validation stack, detect regressions, and verify that GPU preference never becomes a hard dependency.

The executable implementation is `scripts/debug_repo.py`. It emits `.audit/debug.json`. Missing local toolchains are recorded as skipped locally but are mandatory in CI.
