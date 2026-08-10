#!/usr/bin/env bash
set -euo pipefail

ncu \
  --set full \
  --kernel-name-base demangled \
  --kernel-name 'regex:.*matmul_m19_wmma_shared_kernel.*' \
  --launch-skip 1 \
  --launch-count 1 \
  ./build/matmul_m20_bench \
    --warmup 1 \
    --iterations 1 \
    --rounds 1
