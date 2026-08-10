#pragma once

#include <cuda_fp16.h>

float benchmark_wmma_m18_cuda(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_wmma_m19_shared_cuda(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);

float benchmark_wmma_m21_pair2_cuda(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);

float benchmark_wmma_m22_grid64_cuda(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);

float benchmark_wmma_m22_quad4_cuda(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);

// Final promoted Tensor Core kernel: Milestone 22 quad4.
float benchmark_wmma_final_cuda(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);

