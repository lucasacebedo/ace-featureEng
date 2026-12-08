from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".audit" / "audit.json"


def main() -> int:
    findings: list[dict[str, str]] = []
    required = [
        "README.md",
        "pyproject.toml",
        "rust/Cargo.toml",
        "rust/src/lib.rs",
        "rust/src/arrow_exec.rs",
        "rust/src/temporal.rs",
        "src/ace_feature_eng/budget.py",
        "src/ace_feature_eng/planner.py",
        "src/ace_feature_eng/temporal.py",
        "docs/PERFORMANCE_ARCHITECTURE.md",
        "docs/TEMPORAL_ENGINE.md",
        "docs/PLANNER.md",
        "docs/IMPLEMENTATION_STATUS.md",
        "tests/test_engine_v2.py",
        ".github/workflows/ci.yml",
    ]
    for rel in required:
        if not (ROOT / rel).exists():
            findings.append({"severity": "critical", "message": f"missing required file: {rel}"})

    cargo = (ROOT / "rust/Cargo.toml").read_text()
    for dep in ["arrow-array", "parquet", "pyo3-arrow", "pyo3", "rayon", "wgpu"]:
        if not re.search(rf"^{re.escape(dep)}\s*=", cargo, re.M):
            findings.append({"severity": "critical", "message": f"missing Rust dependency: {dep}"})

    engine = (ROOT / "src/ace_feature_eng/engine.py").read_text()
    for token in ["preview(", "preview_parquet", "max_wait_seconds", "max_memory_mb", "fallback"]:
        if token.lower() not in engine.lower():
            findings.append({"severity": "critical", "message": f"missing execution-safety contract: {token}"})

    performance = (ROOT / "docs/PERFORMANCE_ARCHITECTURE.md").read_text().lower()
    if "no acceleration factor is published" not in performance:
        findings.append({"severity": "critical", "message": "performance publication gate missing"})
    if "datafusion" not in performance or "not defaults yet" not in performance:
        findings.append({"severity": "critical", "message": "experimental backend gate missing"})

    planner = (ROOT / "src/ace_feature_eng/planner.py").read_text().lower()
    if "raw_data_is_not_provided" not in planner or "code_execution_is_not_allowed" not in planner:
        findings.append({"severity": "critical", "message": "agentic planner safety contract missing"})

    forbidden_docs = ["experian", "fico", "equifax", "transunion"]
    for path in list((ROOT / "docs").rglob("*.md")) + [ROOT / "README.md"]:
        text = path.read_text(errors="ignore").lower()
        for token in forbidden_docs:
            if token in text:
                findings.append(
                    {
                        "severity": "critical",
                        "message": f"brand token {token!r} in {path.relative_to(ROOT)}",
                    }
                )

    status = "pass" if not any(item["severity"] == "critical" for item in findings) else "fail"
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"status": status, "findings": findings}, indent=2))
    print(OUT.read_text())
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
