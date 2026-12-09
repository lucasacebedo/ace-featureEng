#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

UV_BIN="${UV_BIN:-uv}"
if ! command -v "$UV_BIN" >/dev/null 2>&1; then
  python3 -m pip install --user uv
  UV_BIN="$(python3 -m site --user-base)/bin/uv"
fi

"$UV_BIN" python install 3.13
VENV="${ACE_ARENA_VENV:-$ROOT/.venv-beyondarena}"
if [ ! -x "$VENV/bin/python" ]; then
  "$UV_BIN" venv --python 3.13 "$VENV"
fi

source "$VENV/bin/activate"
"$UV_BIN" pip install --upgrade pip maturin
"$UV_BIN" pip install -e "$ROOT"

VARCLUS_DIR="${ACE_VARCLUS_DIR:-$ROOT/.bench_deps/ace-varclus}"
if [ ! -d "$VARCLUS_DIR/.git" ]; then
  mkdir -p "$ROOT/.bench_deps"
  git clone --depth 1 https://github.com/lucasacebedo/ace-varclus.git "$VARCLUS_DIR"
else
  git -C "$VARCLUS_DIR" pull --ff-only
fi
"$UV_BIN" pip install -e "$VARCLUS_DIR"

TABARENA_DIR="${TABARENA_DIR:-$ROOT/.bench_deps/tabarena}"
if [ ! -d "$TABARENA_DIR/.git" ]; then
  git clone --depth 1 https://github.com/autogluon/tabarena.git "$TABARENA_DIR"
else
  git -C "$TABARENA_DIR" pull --ff-only
fi

# Avoid the very heavy benchmark extra (TabPFN/torch model zoo).  We only need
# the Arena runner, Data Foundry, and ConfigSpace to materialize the 142 tasks.
"$UV_BIN" pip install --prerelease=allow -e "$TABARENA_DIR/packages/tabarena[data-foundry,search_spaces,preprocessing]"

THREADS="$(sysctl -n hw.logicalcpu 2>/dev/null || sysctl -n hw.ncpu)"
export RAYON_NUM_THREADS="$THREADS"
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
export RUSTFLAGS="-C target-cpu=native"
export PYTHONHASHSEED=0

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RESULTS="$ROOT/benchmarks/results/beyondarena_$STAMP"

echo "BeyondArena robustness run"
echo "ace-featureEng: $(git rev-parse --short HEAD)"
echo "ace-varclus:    $(git -C "$VARCLUS_DIR" rev-parse --short HEAD)"
echo "TabArena:       $(git -C "$TABARENA_DIR" rev-parse --short HEAD)"
echo "Python:         $(python --version)"
echo "Results:        $RESULTS"

python "$ROOT/benchmarks/run_beyondarena_smoke.py" \
  --results-dir "$RESULTS" \
  "$@"
