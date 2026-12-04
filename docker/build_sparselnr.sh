#!/usr/bin/env bash
set -euo pipefail

SPLNR="${1:-/opt/SparseLNR}"
BENCH="${2:-/opt/prisma-bench}"
OUT="${3:-$BENCH/einsum/build}"
mkdir -p "$OUT"
echo "  CC run_sparselnr.cpp"
g++ -std=c++17 -O3 -fopenmp -I"$SPLNR/include" -I"$BENCH" \
  "$BENCH/einsum/run_sparselnr.cpp" -o "$OUT/run_sparselnr_generic" \
  -L"$SPLNR/build/lib" -ltaco -Wl,-rpath,"$SPLNR/build/lib" -ldl
echo "Built: $OUT/run_sparselnr_generic"
