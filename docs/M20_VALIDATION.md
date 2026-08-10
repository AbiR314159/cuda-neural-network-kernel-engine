# Milestone 20 validation

M20 adds a cuBLAS mixed-precision Tensor Core reference without changing M19.
Host checks validate FP16 input types, FP32 compute/output, row-major mapping,
controlled benchmark integration, cuBLAS linkage, and shell syntax.

Actual CUDA compilation and T4 execution remain hardware tests in Colab.
