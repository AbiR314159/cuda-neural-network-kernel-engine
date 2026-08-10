#!/usr/bin/env bash
set -euo pipefail

rm -rf build-regreport

cmake -S . -B build-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-regreport -j2 2>&1 | tee results/register_report.txt

echo
echo "Look for the ptxas line for matmul_swizzled_regbudget_kernel."
echo "Target: 64 registers/thread or fewer."
