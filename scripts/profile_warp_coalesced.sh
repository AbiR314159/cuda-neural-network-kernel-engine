#!/usr/bin/env bash
set -euo pipefail

ncu \
  --set full \
  --kernel-name-base demangled \
  --kernel-name 'regex:.*matmul_warp_coalesced_kernel.*' \
  --launch-skip 1 \
  --launch-count 1 \
  ./build/matmul_bench \
    --size 1024 \
    --warmup 1 \
    --iterations 1
