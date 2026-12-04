#!/usr/bin/env bash
# TODO: replace this script to the `artifact.py`
set -euo pipefail
cd "$(dirname "$0")/../prisma-bench/einsum" 2>/dev/null || cd /opt/prisma-bench/einsum

SIZES="${SIZES:-128,256,512}"
DENS="${DENS:-0.1,0.01,0.001}"
THREADS="${THREADS:-1,8}"
REPS="${REPS:-10}"
MODES="${MODES:-prisma-lazy,prisma-assemble,prisma-parallel-lazy,galley,taco,sparseauto}"
ESTIMATOR="${ESTIMATOR:-dcstats}"
TIMEOUT="${TIMEOUT:-1800}"
CHECK="${CHECK:-true}"
SAVE_PLANS="${SAVE_PLANS:-}"
OUT_DIR="${OUT_DIR:-$PWD}"
mkdir -p "$OUT_DIR"
OUT="$OUT_DIR/results.csv"
PLANARG=()
[ -n "$SAVE_PLANS" ] && PLANARG=(--save-plans)

echo "== benchmarking [$MODES] est=$ESTIMATOR (sizes=$SIZES dens=$DENS threads=$THREADS reps=$REPS)${SAVE_PLANS:+ save-plans} =="
rm -f "$OUT"
python3 bench_modes.py --sizes "$SIZES" --dens "$DENS" --threads "$THREADS" \
  --reps "$REPS" --modes "$MODES" --check "$CHECK" --estimator "$ESTIMATOR" \
  --timeout "$TIMEOUT" "${PLANARG[@]}" --out "$OUT"

echo "== done -> $OUT =="
wc -l "$OUT"
[ -n "$SAVE_PLANS" ] && {
  [ -f "$OUT_DIR/prisma.json" ] && echo "   plans -> $OUT_DIR/prisma.json"
  [ -f "$OUT_DIR/galley.json" ] && echo "   plans -> $OUT_DIR/galley.json"
} || true
