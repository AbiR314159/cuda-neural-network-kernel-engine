#pragma once

#include <cstddef>
#include <vector>

void matmul_cpu(const float* a, const float* b, float* c, int m, int n, int k);

float benchmark_matmul_naive_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);

float benchmark_matmul_tiled_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int tile_size,
    int warmup_iterations,
    int benchmark_iterations);



float benchmark_matmul_register_tiled_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_matmul_warp_coalesced_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_matmul_warp_swizzled_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_matmul_swizzled_regbudget_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_matmul_2d_register_tile_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_matmul_2d_padded_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_matmul_2d_padded_regbudget_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_matmul_grid_balanced_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_matmul_grid_balanced_k16_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_matmul_grid_balanced_k16_scalar_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_matmul_grid_balanced_k16_relaxed_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_matmul_grid_balanced_k16_unroll8_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);

float benchmark_matmul_grid_balanced_k16_unroll4_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);


float benchmark_matmul_m17_1024_full_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);

float benchmark_matmul_m17_1024_unroll8_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);

float benchmark_cublas_sgemm(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations);

bool allclose(
    const std::vector<float>& expected,
    const std::vector<float>& actual,
    float atol = 1e-3f,
    float rtol = 1e-3f,
    std::size_t* first_bad_index = nullptr);
