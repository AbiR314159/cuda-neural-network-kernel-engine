#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
rm -rf build-m18-regreport

cmake -S . -B build-m18-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-m18-regreport -j2 2>&1 \
  | tee results/milestone18_register_report.txt

echo
echo "Look for:"
echo "  matmul_m18_wmma_baseline_kernel"
echo "  matmul_m17_1024_full_kernel"
