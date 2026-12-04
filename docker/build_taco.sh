#!/usr/bin/env bash
set -euo pipefail

TACO="${1:-/opt/taco}"
BENCH="${2:-/opt/prisma-bench}"
OUT="${3:-$BENCH/einsum/build}"
mkdir -p "$OUT"
echo "  CC taco_runner.cpp"
g++ -std=c++17 -O3 -I"$TACO/include" -I"$BENCH" \
  "$BENCH/einsum/taco_runner.cpp" -o "$OUT/taco_runner" \
  -L"$TACO/build/lib" -ltaco -Wl,-rpath,"$TACO/build/lib" -ldl
echo "Built: $OUT/taco_runner"
