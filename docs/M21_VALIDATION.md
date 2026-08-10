# Milestone 21 validation

M21 targets the M19 profiler's dominant MIO/shared-memory stall behavior.

Host validation checks:

- exact 64x128 output coverage
- 16 warps / 512-thread block geometry
- exact 8x16 = 128-block grid
- exact one-time cooperative staging of A 64x64
- exact one-time cooperative staging of B 64x128
- WMMA shared-memory leading-dimension requirements
- 32-byte fragment-start alignment
- two accumulator fragments per warp
- M19 baseline preserved
- controlled benchmark and cuBLAS reference integration
- shell-script syntax

The local environment cannot execute CUDA kernels, so actual ptxas register
pressure and T4 performance remain Colab hardware tests.
