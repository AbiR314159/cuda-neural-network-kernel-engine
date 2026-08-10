#!/usr/bin/env bash
set -euo pipefail

ncu \
  --set full \
  --kernel-name-base demangled \
  --kernel-name 'regex:.*matmul_m18_wmma_baseline_kernel.*' \
  --launch-skip 1 \
  --launch-count 1 \
  ./build/matmul_m18_bench \
    --warmup 1 \
    --iterations 1 \
    --rounds 1
