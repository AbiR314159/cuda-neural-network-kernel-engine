#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
rm -rf build-m21-regreport

cmake -S . -B build-m21-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-m21-regreport -j2 2>&1 \
  | tee results/milestone21_register_report.txt

echo
echo "Compare:"
echo "  matmul_m19_wmma_shared_kernel"
echo "  matmul_m21_wmma_pair2_kernel"
echo
echo "Watch register count, spill stores/loads, and static shared memory."
