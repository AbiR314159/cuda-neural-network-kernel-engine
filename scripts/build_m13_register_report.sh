#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
rm -rf build-m13-regreport

cmake -S . -B build-m13-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-m13-regreport -j2 2>&1 \
  | tee results/milestone13_register_report.txt

echo
echo "Find: matmul_grid_balanced_k16_kernel"
echo "Target: <=73 registers/thread, zero spills."
