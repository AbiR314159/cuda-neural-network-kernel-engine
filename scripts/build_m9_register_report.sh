#!/usr/bin/env bash
set -euo pipefail

mkdir -p results
rm -rf build-m9-regreport

cmake -S . -B build-m9-regreport \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_FLAGS="-Xptxas=-v"

cmake --build build-m9-regreport -j2 2>&1 \
  | tee results/milestone9_register_report.txt

echo
echo "Find: matmul_2d_register_tile_kernel"
