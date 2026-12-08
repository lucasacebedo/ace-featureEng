#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

THREADS="$(sysctl -n hw.logicalcpu 2>/dev/null || sysctl -n hw.ncpu)"
export RAYON_NUM_THREADS="$THREADS"
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
export RUSTFLAGS="-C target-cpu=native"
export PYTHONHASHSEED=0

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV="${ACE_BENCH_VENV:-$ROOT/.venv-risk-bench}"

if [ ! -x "$VENV/bin/python" ]; then
  "$PYTHON_BIN" -m venv "$VENV"
fi

source "$VENV/bin/activate"
python -m pip install --upgrade pip "maturin>=1.16,<2"
python -m pip install -e ".[risk-benchmark]"
maturin develop --release

VARCLUS_DIR="${ACE_VARCLUS_DIR:-$(cd "$ROOT/.." && pwd)/ace-varclus}"
if [ ! -f "$VARCLUS_DIR/pyproject.toml" ]; then
  VARCLUS_DIR="$ROOT/.bench_deps/ace-varclus"
  if [ ! -d "$VARCLUS_DIR/.git" ]; then
    mkdir -p "$ROOT/.bench_deps"
    git clone --depth 1 https://github.com/lucasacebedo/ace-varclus.git "$VARCLUS_DIR"
  else
    git -C "$VARCLUS_DIR" pull --ff-only
  fi
fi

(
  cd "$VARCLUS_DIR"
  python -m pip install -e .
  maturin develop --release
)

echo "Using $THREADS logical CPU threads"
echo "ace-featureEng: $ROOT"
echo "ace-varclus:    $VARCLUS_DIR"
python benchmarks/risk_suite.py "$@"
