#!/usr/bin/env bash
set -euo pipefail

ncu \
  --set full \
  --kernel-name-base demangled \
  --kernel-name 'regex:.*matmul_m22_wmma_quad4_kernel.*' \
  --launch-skip 1 \
  --launch-count 1 \
  ./build/matmul_final_bench
