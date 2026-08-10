#!/usr/bin/env bash
set -euo pipefail

BINARY=${1:-./build/matmul_bench}
mkdir -p results

OUT="results/matmul_$(date +%Y%m%d_%H%M%S).txt"

for SIZE in 128 256 512 1024; do
  echo "===== size=${SIZE} =====" | tee -a "$OUT"
  "$BINARY" --size "$SIZE" --warmup 5 --iterations 20 | tee -a "$OUT"
  echo | tee -a "$OUT"
done

echo "Saved benchmark results to $OUT"
