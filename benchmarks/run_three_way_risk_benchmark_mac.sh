#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

THREADS="$(sysctl -n hw.logicalcpu 2>/dev/null || sysctl -n hw.ncpu)"
export ACE_BENCH_THREADS="$THREADS"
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

if [ "$(uname -s)" = "Darwin" ]; then
  LIBOMP_CANDIDATES=(
    "/opt/homebrew/opt/libomp/lib/libomp.dylib"
    "/usr/local/opt/libomp/lib/libomp.dylib"
  )
  LIBOMP_FOUND=0
  for candidate in "${LIBOMP_CANDIDATES[@]}"; do
    if [ -f "$candidate" ]; then
      LIBOMP_FOUND=1
      break
    fi
  done
  if [ "$LIBOMP_FOUND" -eq 0 ]; then
    if command -v brew >/dev/null 2>&1; then
      echo "Installing Homebrew libomp required by XGBoost..."
      brew install libomp
    else
      echo "ERROR: XGBoost on macOS requires libomp." >&2
      echo "Install Homebrew and run: brew install libomp" >&2
      exit 1
    fi
  fi
fi

python -m pip install --upgrade pip "maturin>=1.16,<2"
python -m pip install --upgrade "setuptools<81"
python -m pip install -e ".[comparison-benchmark]"
maturin develop --release

FT_VENV="$ROOT/.venv-featuretools312"
UV_BIN="$VENV/bin/uv"
if [ ! -x "$UV_BIN" ]; then
  echo "ERROR: uv was not installed in the comparison environment." >&2
  exit 1
fi
if [ ! -x "$FT_VENV/bin/python" ]; then
  "$UV_BIN" python install 3.12
  "$UV_BIN" venv --python 3.12 "$FT_VENV"
fi
"$UV_BIN" pip install --python "$FT_VENV/bin/python"   "setuptools<81"   "pandas==2.2.3"   "pyarrow>=18,<19"   "featuretools==1.31.0"   "woodwork==0.31.0"
export FEATURETOOLS_PYTHON="$FT_VENV/bin/python"

VARCLUS_DIR="${ACE_VARCLUS_DIR:-$ROOT/.bench_deps/ace-varclus}"
if [ ! -f "$VARCLUS_DIR/pyproject.toml" ]; then
  mkdir -p "$ROOT/.bench_deps"
  git clone --depth 1 https://github.com/lucasacebedo/ace-varclus.git "$VARCLUS_DIR"
else
  git -C "$VARCLUS_DIR" pull --ff-only
fi

(
  cd "$VARCLUS_DIR"
  python -m pip install -e .
  maturin develop --release
)

echo "Using $THREADS logical CPU threads"
echo "ace-featureEng: $ROOT"
echo "ace-varclus:    $VARCLUS_DIR"
python benchmarks/three_way_risk_benchmark.py "$@"
