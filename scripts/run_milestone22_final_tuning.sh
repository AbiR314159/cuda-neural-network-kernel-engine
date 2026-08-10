#!/usr/bin/env bash
set -euo pipefail

./build/matmul_m22_bench \
  --warmup 20 \
  --iterations 200 \
  --rounds 16
