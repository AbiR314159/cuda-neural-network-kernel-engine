# Milestone 17 validation

Before packaging, the exact-1024 specialization was checked for:

- correct 8x19 launch geometry
- four-block launch-bound target
- no runtime M/N/K arguments in the specialized device kernels
- correct K=16 shared-memory A staging
- correct XOR A read mapping
- complete B tile staging
- interior and final-row blocks
- first, middle, and final K tiles
- exact one-write coverage of all 1024x1024 output elements
- no out-of-range output writes
- shell-script syntax

The local validation environment does not provide an NVIDIA GPU/NVCC.
CUDA compilation, ptxas register/spill counts, and performance therefore
remain hardware tests performed on the Tesla T4 in Colab.
