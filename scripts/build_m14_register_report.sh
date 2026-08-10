#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
rm -rf build-m14-regreport

cmake -S . -B build-m14-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-m14-regreport -j2 2>&1 \
  | tee results/milestone14_register_report.txt

echo
echo "Find: matmul_grid_balanced_k16_scalar_kernel"
echo "Targets:"
echo "  <=73 registers/thread"
echo "  0-byte stack frame"
echo "  0-byte spill stores"
echo "  0-byte spill loads"
