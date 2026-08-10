#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
rm -rf build-m17-regreport

cmake -S . -B build-m17-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-m17-regreport -j2 2>&1 \
  | tee results/milestone17_register_report.txt

echo
echo "Compare:"
echo "  matmul_grid_balanced_k16_kernel"
echo "  matmul_m17_1024_full_kernel"
echo "  matmul_m17_1024_unroll8_kernel"
echo
echo "Watch registers, stack frame, spill stores, and spill loads."
