#!/usr/bin/env bash
set -euo pipefail

./build/matmul_ab_bench \
  --size 1024 \
  --warmup 20 \
  --iterations 200 \
  --rounds 10
