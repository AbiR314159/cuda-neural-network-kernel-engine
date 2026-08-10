# Milestone 19 validation

Host-side checks performed before packaging:

- M19 shared-memory WMMA source integration
- K64 staging geometry
- exact cooperative vector coverage of A 32x64 and B 64x64 tiles
- 16-byte alignment of vectorized global/shared copies
- WMMA shared leading dimension is valid for half fragments
- 32-byte alignment of every shared WMMA fragment starting pointer
- exact coverage of all 4096 output WMMA tiles
- representative first/interior/final block and K64 numeric decomposition
- shared-memory footprint fits four blocks within a 64 KiB budget
- all project shell scripts pass `bash -n`
- prior M18 host validation remains passing

The local environment does not provide an NVIDIA GPU or NVCC. Actual CUDA
compilation, ptxas register/spill results, Tensor Core execution, and Tesla T4
performance must be checked in Colab.
