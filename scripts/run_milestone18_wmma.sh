#!/usr/bin/env bash
set -euo pipefail

./build/matmul_m18_bench \
  --warmup 20 \
  --iterations 200 \
  --rounds 10
