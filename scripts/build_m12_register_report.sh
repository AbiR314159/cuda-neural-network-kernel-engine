#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
rm -rf build-m12-regreport

cmake -S . -B build-m12-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-m12-regreport -j2 2>&1 \
  | tee results/milestone12_register_report.txt

echo
echo "Find: matmul_grid_balanced_kernel"
echo "For four 224-thread blocks/SM, register use must be <=73/thread."
