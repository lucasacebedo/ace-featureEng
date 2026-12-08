from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".audit" / "debug.json"


def run(cmd: list[str], required: bool) -> dict:
    if shutil.which(cmd[0]) is None:
        return {"cmd": cmd, "status": "fail" if required else "skip", "reason": f"{cmd[0]} unavailable"}
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return {"cmd": cmd, "status": "pass" if p.returncode == 0 else "fail", "stdout": p.stdout[-4000:], "stderr": p.stderr[-4000:]}


def main() -> int:
    ci = __import__("os").environ.get("ACE_STRICT_CI") == "1"
    checks = [
        run([sys.executable, "-m", "pytest", "-q"], required=True),
        run([sys.executable, "-m", "compileall", "-q", "src", "tests", "scripts"], required=True),
        run(["cargo", "fmt", "--manifest-path", "rust/Cargo.toml", "--", "--check"], required=ci),
        run(["cargo", "clippy", "--manifest-path", "rust/Cargo.toml", "--all-targets", "--", "-D", "warnings"], required=ci),
        run(["cargo", "test", "--manifest-path", "rust/Cargo.toml"], required=ci),
    ]
    status = "pass" if all(c["status"] != "fail" for c in checks) else "fail"
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"status": status, "ci": ci, "checks": checks}, indent=2))
    print(OUT.read_text())
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
