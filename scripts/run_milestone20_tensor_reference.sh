#!/usr/bin/env bash
set -euo pipefail

./build/matmul_m20_bench \
  --warmup 20 \
  --iterations 200 \
  --rounds 12
