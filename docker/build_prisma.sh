#!/usr/bin/env bash
set -euo pipefail

PRISMA="${1:-/opt/prisma}"
BENCH="${2:-/opt/prisma-bench}"
OUT="${3:-$BENCH/build}"
LLVM_VER="${LLVM_VER:-21}"
LLVM_CONFIG="${LLVM_CONFIG:-llvm-config-$LLVM_VER}"
LLVM_LIB="$($LLVM_CONFIG --libdir)"
LLVM_INC="$($LLVM_CONFIG --includedir)"

mkdir -p "$OUT"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

CXXFLAGS="$($LLVM_CONFIG --cxxflags) -O3 -I$LLVM_INC -I$PRISMA/include -std=c++23 -fPIC -fexceptions"

# prisma library sources used by the runner
SRCS="codegen/lib_call codegen/library codegen/loop_gen scheduling/kernel_parser \
      scheduling/scheduler passes/fusion"

BRIDGE='s/mlir::arith::(ConstantIntOp|ConstantIndexOp|ConstantOp)::create\(\s*b,\s*loc,/b.create<mlir::arith::$1>(loc,/g'

objs=()
for s in $SRCS; do
  base="$(basename "$s")"
  cp "$PRISMA/src/$s.cpp" "$WORK/$base.cpp"
  perl -0777 -i -pe "$BRIDGE" "$WORK/$base.cpp"
  echo "  CC $base.cpp"
  g++-14 $CXXFLAGS -c "$WORK/$base.cpp" -o "$OUT/$base.o"
  objs+=("$OUT/$base.o")
done

echo "  CC prisma_runner.cpp"
g++-14 $CXXFLAGS -I"$BENCH" -c "$BENCH/runners/prisma_runner.cpp" -o "$OUT/prisma_runner.o"

echo "  LD einsum_run_prisma"
# -rdynamic exports the allocator's extern "C" symbols so the JIT can resolve them.
g++-14 -o "$OUT/einsum_run_prisma" "$OUT/prisma_runner.o" "${objs[@]}" \
  -L"$LLVM_LIB" -lMLIR -lMLIRExecutionEngineShared "-lLLVM-$LLVM_VER" \
  -lopenblas -lpthread -ldl -Wl,-rpath,"$LLVM_LIB" -rdynamic

echo "Built: $OUT/einsum_run_prisma"
