#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
rm -rf build-m10-regreport

cmake -S . -B build-m10-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-m10-regreport -j2 2>&1 \
  | tee results/milestone10_register_report.txt

echo
echo "Find: matmul_2d_padded_kernel"
