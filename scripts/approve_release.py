from __future__ import annotations

import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / ".audit"


def load(name: str) -> dict[str, object]:
    path = OUTDIR / name
    return json.loads(path.read_text()) if path.exists() else {"status": "missing"}


def main() -> int:
    audit = load("audit.json")
    debug = load("debug.json")
    dependency_text = (ROOT / "docs/DEPENDENCIES.md").read_text()
    baseline_ok = "2026-12-08" in dependency_text
    approved = audit.get("status") == "pass" and debug.get("status") == "pass" and baseline_ok
    result = {
        "approved": approved,
        "date": date.today().isoformat(),
        "audit": audit.get("status"),
        "debug": debug.get("status"),
        "dependency_baseline_current": baseline_ok,
    }
    OUTDIR.mkdir(exist_ok=True)
    (OUTDIR / "approval.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if approved else 1


if __name__ == "__main__":
    raise SystemExit(main())
