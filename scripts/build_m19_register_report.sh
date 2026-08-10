#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
rm -rf build-m19-regreport

cmake -S . -B build-m19-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-m19-regreport --target matmul_m19_bench -j2 2>&1 \
  | tee results/milestone19_register_report.txt

echo
echo "Compare:"
echo "  matmul_m18_wmma_baseline_kernel"
echo "  matmul_m19_wmma_shared_kernel"
echo
echo "Watch registers, stack frame, spill stores/loads, and shared memory."
