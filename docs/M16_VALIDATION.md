# Milestone 16 Validation

This package was independently checked before delivery.

## Tests performed

1. CPU emulation of the exact 56x128 / K=16 block, thread, shared-memory,
   XOR-layout, and boundary mapping.
2. Comparison against NumPy matrix multiplication.
3. Tested dimensions:
   - 1x1 * 1x1
   - 3x5 * 5x7
   - 8x4 * 4x9
   - 55x15 * 15x127
   - 56x16 * 16x128
   - 57x17 * 17x129
   - 13x31 * 31x21
   - 60x33 * 33x65
   - 5x19 * 19x140
4. Source integration checks for M13, M16 unroll8, and M16 unroll4.
5. Confirmed both M16 variants retain `__launch_bounds__(224, 4)`.
6. Confirmed benchmark wrappers and profiler scripts target the intended kernels.
7. Shell scripts were syntax-checked with `bash -n`.

All host-side tests passed.

## Important limitation

The validation environment does not contain an NVIDIA GPU or `nvcc`.
Therefore actual CUDA compilation, ptxas register/spill results, and GPU
performance cannot be independently reproduced here. Those must still be run
on the Tesla T4 environment.

The M16 variants are experiments. M13 remains the known-good performance
baseline until the T4 benchmark and ptxas report show otherwise.
