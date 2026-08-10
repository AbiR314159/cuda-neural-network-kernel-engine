#pragma once

#include <cuda_fp16.h>

float benchmark_cublas_tensor_fp16_fp32(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);
