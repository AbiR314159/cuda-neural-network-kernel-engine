#!/usr/bin/env bash
set -euo pipefail

BINARY=${1:-./build/matmul_bench}
SIZE=${2:-1024}

mkdir -p results/profiles

ncu \
  --set full \
  --export "results/profiles/naive_${SIZE}" \
  "$BINARY" --size "$SIZE" --warmup 1 --iterations 1
