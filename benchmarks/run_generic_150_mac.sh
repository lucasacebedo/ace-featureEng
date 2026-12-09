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

VENV="${ACE_BENCH_VENV:-$ROOT/.venv-risk-bench}"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi

source "$VENV/bin/activate"
python -m pip install -e ".[risk-benchmark]"

VARCLUS_DIR="${ACE_VARCLUS_DIR:-$ROOT/.bench_deps/ace-varclus}"
if [ ! -f "$VARCLUS_DIR/pyproject.toml" ]; then
  mkdir -p "$ROOT/.bench_deps"
  git clone https://github.com/lucasacebedo/ace-varclus.git "$VARCLUS_DIR"
fi
git -C "$VARCLUS_DIR" pull --ff-only
python -m pip install -e "$VARCLUS_DIR"

echo "Using $THREADS logical CPU threads"
echo "ace-featureEng: $ROOT"
echo "ace-varclus:    $VARCLUS_DIR"

python benchmarks/generic_150_suite.py "$@"
