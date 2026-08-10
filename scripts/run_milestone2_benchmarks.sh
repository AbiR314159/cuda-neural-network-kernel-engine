#!/usr/bin/env bash
set -euo pipefail

for size in 256 512 1024; do
  echo "========== ${size} =========="
  ./build/matmul_bench --size "${size}" --warmup 10 --iterations 50
  echo
done
