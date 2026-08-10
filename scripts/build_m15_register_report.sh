#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
rm -rf build-m15-regreport

cmake -S . -B build-m15-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-m15-regreport -j2 2>&1 \
  | tee results/milestone15_register_report.txt

echo
echo "Compare these two kernels:"
echo "  matmul_grid_balanced_k16_kernel"
echo "  matmul_grid_balanced_k16_relaxed_kernel"
echo
echo "The relaxed kernel target is:"
echo "  0-byte stack frame"
echo "  0-byte spill stores"
echo "  0-byte spill loads"
echo "Register count may intentionally rise above 73."
