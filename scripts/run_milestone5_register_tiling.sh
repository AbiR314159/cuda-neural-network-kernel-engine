#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
out="results/milestone5_register_tiling.txt"
: > "$out"

for size in 256 512 1024 2048; do
  {
    echo "========== ${size} =========="
    ./build/matmul_bench \
      --size "${size}" \
      --warmup 10 \
      --iterations 50
    echo
  } | tee -a "$out"
done

echo "Saved benchmark log to: $out"
