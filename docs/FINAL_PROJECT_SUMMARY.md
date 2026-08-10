# Final project summary

## Goal

Build and optimize a CUDA GEMM implementation from first principles, measure
each optimization with controlled benchmarks, and compare the final custom
Tensor Core implementation against cuBLAS.

## Final promoted kernel

`matmul_m22_wmma_quad4_kernel`

- FP16 inputs
- FP32 accumulation/output
- WMMA 16x16x16
- 64x128 output block
- 256 threads / 8 warps
- K64 staging
- 64x72-half A shared tile
- 64x136-half B shared tile
- four output fragments per warp
- 32x32 output region per warp

## Final T4 controlled result

- M21: 15.50887 TFLOP/s median
- M22 grid64: 15.77809 TFLOP/s median
- M22 quad4: 19.75095 TFLOP/s median
- cuBLAS Tensor Core: 30.67616 TFLOP/s median
- quad4 vs M21: 1.27x
- quad4 vs cuBLAS: 64.79%
- quad4 wins vs M21: 16/16
- correctness: PASS, max_abs_error=0

## Engineering lessons demonstrated

- CUDA memory coalescing
- shared-memory tiling
- register tiling
- bank conflicts
- occupancy/register tradeoffs
- block/grid geometry
- controlled A/B benchmarking
- ptxas register/spill inspection
- Nsight Compute profiling
- WMMA/Tensor Core programming
- fragment reuse
- comparison against vendor-tuned cuBLAS

The historical milestone kernels are retained in the repository so the
optimization path can be inspected rather than showing only the final answer.
