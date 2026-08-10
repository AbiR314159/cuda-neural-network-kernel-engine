#!/usr/bin/env bash
set -euo pipefail

./build/matmul_m19_bench \
  --warmup 20 \
  --iterations 200 \
  --rounds 12
