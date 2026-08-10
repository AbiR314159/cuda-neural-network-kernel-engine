#!/usr/bin/env bash
set -euo pipefail

ncu \
  --set full \
  --kernel-name-base demangled \
  --kernel-name 'regex:.*matmul_m21_wmma_pair2_kernel.*' \
  --launch-skip 1 \
  --launch-count 1 \
  ./build/matmul_m21_bench \
    --warmup 1 \
    --iterations 1 \
    --rounds 1
