#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
rm -rf build-m11-regreport

cmake -S . -B build-m11-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-m11-regreport -j2 2>&1 \
  | tee results/milestone11_register_report.txt

echo
echo "Find: matmul_2d_padded_regbudget_kernel"
echo "Target: <=64 registers/thread with zero spills."
