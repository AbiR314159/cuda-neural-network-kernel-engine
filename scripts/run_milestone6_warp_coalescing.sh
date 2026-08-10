#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
out="results/milestone6_warp_coalescing.txt"
: > "$out"

# Stop at 1024 here: the scalar CPU reference makes 2048 unnecessarily slow.
for size in 256 512 1024; do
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
