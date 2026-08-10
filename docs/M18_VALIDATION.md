# Milestone 18 validation

Milestone 18 is the first Tensor Core / WMMA implementation.

Local pre-delivery checks validate:

- WMMA 16x16x16 fragment configuration
- FP16 A/B and FP32 accumulator/output types
- 8-warps-per-block mapping
- exact 1024x1024 tile coverage
- every output WMMA tile covered once
- every A/B/C WMMA tile pointer remains 32-byte aligned
- 1024 leading dimensions satisfy WMMA alignment/stride requirements
- representative 16-wide K decomposition against NumPy
- exactly representable FP16 benchmark input generation
- M18 target/script integration
- shell-script syntax

The local environment has no NVIDIA GPU/NVCC, so compilation and actual
Tensor Core execution are still validated on the Tesla T4 in Colab.
