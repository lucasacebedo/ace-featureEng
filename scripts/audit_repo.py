from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".audit" / "audit.json"


def main() -> int:
    findings = []
    required = [
        "README.md", "pyproject.toml", "rust/Cargo.toml", "rust/src/lib.rs",
        "docs/ARCHITECTURE.md", "docs/CARDINALITY.md", "docs/PERFORMANCE.md",
        "tests/test_reference.py", ".github/workflows/ci.yml",
    ]
    for rel in required:
        if not (ROOT / rel).exists():
            findings.append({"severity": "critical", "message": f"missing required file: {rel}"})

    cargo = (ROOT / "rust/Cargo.toml").read_text()
    for dep in ["pyo3", "rayon", "wgpu", "serde"]:
        if not re.search(rf"^{re.escape(dep)}\s*=", cargo, re.M):
            findings.append({"severity": "critical", "message": f"missing Rust dependency: {dep}"})

    engine = (ROOT / "src/ace_feature_eng/engine.py").read_text()
    if "fallback" not in engine.lower() or "backend" not in engine.lower():
        findings.append({"severity": "critical", "message": "backend fallback telemetry not found"})

    perf = (ROOT / "docs/PERFORMANCE.md").read_text().lower()
    if "not a universal claim" not in perf or "publication gate" not in perf:
        findings.append({"severity": "critical", "message": "performance claim guard missing"})

    forbidden_docs = ["experian", "fico", "equifax", "transunion"]
    for path in list((ROOT / "docs").rglob("*.md")) + [ROOT / "README.md"]:
        text = path.read_text(errors="ignore").lower()
        for token in forbidden_docs:
            if token in text:
                findings.append({"severity": "critical", "message": f"brand token {token!r} in {path.relative_to(ROOT)}"})

    status = "pass" if not any(f["severity"] == "critical" for f in findings) else "fail"
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"status": status, "findings": findings}, indent=2))
    print(OUT.read_text())
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
