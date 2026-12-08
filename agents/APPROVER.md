# Approver agent

Purpose: approve a release only after Auditor and Debugger both pass and the dependency baseline is current.

The executable implementation is `scripts/approve_release.py`. It emits `.audit/approval.json` and exits non-zero on any unmet gate.
