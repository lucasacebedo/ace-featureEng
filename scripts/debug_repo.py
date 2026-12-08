from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".audit" / "debug.json"


def run(cmd: list[str], *, required: bool = True) -> dict[str, object]:
    executable = cmd[0]
    available = (
        True if executable == sys.executable else shutil.which(executable) is not None
    )
    if not available:
        return {
            "cmd": cmd,
            "status": "fail" if required else "skip",
            "reason": f"{executable} unavailable",
        }
    env = os.environ.copy()
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    process = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    return {
        "cmd": cmd,
        "status": "pass" if process.returncode == 0 else "fail",
        "stdout": process.stdout[-8000:],
        "stderr": process.stderr[-8000:],
    }


def main() -> int:
    strict_ci = os.environ.get("ACE_STRICT_CI") == "1"
    checks = [
        run([sys.executable, "-m", "pytest", "-q"]),
        run([sys.executable, "-m", "compileall", "-q", "src", "tests", "scripts", "benchmarks"]),
        run(["ruff", "check", "src", "tests", "scripts", "benchmarks"], required=strict_ci),
        run(["cargo", "fmt", "--manifest-path", "rust/Cargo.toml", "--", "--check"], required=strict_ci),
        run(
            [
                "cargo",
                "clippy",
                "--release",
                "--manifest-path",
                "rust/Cargo.toml",
                "--all-targets",
                "--",
                "-D",
                "warnings",
            ],
            required=strict_ci,
        ),
        run(
            ["cargo", "test", "--release", "--manifest-path", "rust/Cargo.toml"],
            required=strict_ci,
        ),
    ]
    status = "pass" if all(check["status"] != "fail" for check in checks) else "fail"
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"status": status, "ci": strict_ci, "checks": checks}, indent=2))
    print(OUT.read_text())
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
