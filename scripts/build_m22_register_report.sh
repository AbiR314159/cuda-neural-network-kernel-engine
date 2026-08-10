#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
rm -rf build-m22-regreport

cmake -S . -B build-m22-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-m22-regreport -j2 2>&1 \
  | tee results/milestone22_register_report.txt

echo
echo "Compare:"
echo "  matmul_m21_wmma_pair2_kernel"
echo "  matmul_m22_wmma_grid64_kernel"
echo "  matmul_m22_wmma_quad4_kernel"
echo
echo "Watch registers, spills, and static shared memory."
