# Auditor agent

Purpose: validate architecture, dependency policy, performance-claim discipline, CPU fallback, documentation coverage, test presence and release metadata.

The executable implementation is `scripts/audit_repo.py`. It emits `.audit/audit.json` and fails closed on critical findings.
