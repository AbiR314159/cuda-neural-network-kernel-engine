#include "benchmark_validation.hpp"
#include "cublas_tensor.hpp"
#include "cuda_check.hpp"
#include "matmul.hpp"
#include "wmma_matmul.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int N = 1024;

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    if (n & 1U) return values[n / 2];
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

double mean(const std::vector<double>& values) {
    return std::accumulate(values.begin(), values.end(), 0.0) /
           static_cast<double>(values.size());
}

double to_gflops(float ms) {
    const double ops =
        2.0 *
        static_cast<double>(N) *
        static_cast<double>(N) *
        static_cast<double>(N);

    return ops / (static_cast<double>(ms) * 1.0e6);
}

void fill_inputs(
    std::vector<float>& fp32,
    std::vector<__half>& fp16,
    unsigned seed) {

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-8, 8);

    for (std::size_t i = 0; i < fp32.size(); ++i) {
        const float v =
            static_cast<float>(dist(rng)) * 0.125f;
        fp32[i] = v;
        fp16[i] = __float2half_rn(v);
    }
}

bool check_result(
    const std::vector<float>& reference,
    const std::vector<float>& actual,
    float atol,
    float rtol,
    float& max_abs) {

    max_abs = 0.0f;

    for (std::size_t i = 0; i < reference.size(); ++i) {
        const float diff =
            std::abs(reference[i] - actual[i]);

        max_abs = std::max(max_abs, diff);

        const float limit =
            atol + rtol * std::abs(reference[i]);

        if (!benchmark_error_within_tolerance(diff, limit)) return false;
    }

    return true;
}

}  // namespace

int main() {
    constexpr int warmup = 20;
    constexpr int iterations = 200;
    constexpr int rounds = 12;

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    std::cout
        << "Final GPU Kernel Engine benchmark\n"
        << "GPU: " << prop.name << "\n"
        << "Matrix: 1024x1024 * 1024x1024\n"
        << "Custom: M22 quad4 FP16 Tensor Core -> FP32\n"
        << "Reference: cuBLAS Tensor Core FP16 -> FP32\n"
        << "Rounds: " << rounds << "\n\n";

    const std::size_t elements =
        static_cast<std::size_t>(N) *
        static_cast<std::size_t>(N);

    std::vector<float> h_a(elements);
    std::vector<float> h_b(elements);
    std::vector<__half> h_a_half(elements);
    std::vector<__half> h_b_half(elements);
    std::vector<float> h_ref(elements);
    std::vector<float> h_out(elements);

    fill_inputs(h_a, h_a_half, 23001U);
    fill_inputs(h_b, h_b_half, 23002U);

    std::cout << "Building CPU reference...\n";

    matmul_cpu(
        h_a.data(),
        h_b.data(),
        h_ref.data(),
        N, N, N);

    __half* d_a = nullptr;
    __half* d_b = nullptr;
    float* d_c = nullptr;

    CUDA_CHECK(cudaMalloc(&d_a, elements * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b, elements * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_c, elements * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        d_a,
        h_a_half.data(),
        elements * sizeof(__half),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_b,
        h_b_half.data(),
        elements * sizeof(__half),
        cudaMemcpyHostToDevice));

    (void)benchmark_wmma_final_cuda(
        d_a, d_b, d_c,
        N, N, N,
        1, 1);

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        h_out.data(),
        d_c,
        elements * sizeof(float),
        cudaMemcpyDeviceToHost));

    float max_abs = 0.0f;
    const bool ok =
        check_result(
            h_ref,
            h_out,
            5e-2f,
            2e-3f,
            max_abs);

    std::cout
        << "Correctness final kernel: "
        << (ok ? "PASS" : "FAIL")
        << "  max_abs_error="
        << max_abs
        << "\n";

    if (!ok) {
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        return EXIT_FAILURE;
    }

    // Precondition both paths.
    (void)benchmark_wmma_final_cuda(
        d_a, d_b, d_c,
        N, N, N,
        10, 30);

    (void)benchmark_cublas_tensor_fp16_fp32(
        d_a, d_b, d_c,
        N, N, N,
        10, 30);

    std::vector<double> custom;
    std::vector<double> cublas;
    std::vector<double> ratios;

    int custom_wins = 0;

    std::cout
        << "\n"
        << std::left
        << std::setw(7) << "Round"
        << std::setw(18) << "Order"
        << std::setw(18) << "Custom GFLOP/s"
        << std::setw(18) << "cuBLAS GFLOP/s"
        << "Custom/cuBLAS\n";

    for (int r = 0; r < rounds; ++r) {
        float custom_ms = 0.0f;
        float cublas_ms = 0.0f;

        if ((r & 1) == 0) {
            custom_ms =
                benchmark_wmma_final_cuda(
                    d_a, d_b, d_c,
                    N, N, N,
                    warmup, iterations);

            cublas_ms =
                benchmark_cublas_tensor_fp16_fp32(
                    d_a, d_b, d_c,
                    N, N, N,
                    warmup, iterations);
        } else {
            cublas_ms =
                benchmark_cublas_tensor_fp16_fp32(
                    d_a, d_b, d_c,
                    N, N, N,
                    warmup, iterations);

            custom_ms =
                benchmark_wmma_final_cuda(
                    d_a, d_b, d_c,
                    N, N, N,
                    warmup, iterations);
        }

        const double cg = to_gflops(custom_ms);
        const double bg = to_gflops(cublas_ms);
        const double ratio = cg / bg;

        custom.push_back(cg);
        cublas.push_back(bg);
        ratios.push_back(ratio);

        if (cg > bg) ++custom_wins;

        std::cout
            << std::left
            << std::setw(7) << (r + 1)
            << std::setw(18)
            << ((r & 1) == 0
                ? "Custom>cuBLAS"
                : "cuBLAS>Custom")
            << std::fixed
            << std::setprecision(2)
            << std::setw(18) << cg
            << std::setw(18) << bg
            << ratio << "x\n";
    }

    std::cout
        << "\n=== FINAL SUMMARY ===\n"
        << std::fixed
        << std::setprecision(2)
        << "Custom M22 quad4 median:    "
        << median(custom)
        << " GFLOP/s\n"
        << "cuBLAS Tensor Core median: "
        << median(cublas)
        << " GFLOP/s\n"
        << "Custom mean:                "
        << mean(custom)
        << " GFLOP/s\n"
        << "cuBLAS mean:                "
        << mean(cublas)
        << " GFLOP/s\n"
        << "Median custom/cuBLAS:       "
        << median(ratios)
        << "x\n"
        << "Custom wins vs cuBLAS:      "
        << custom_wins
        << "/"
        << rounds
        << "\n";

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

    return EXIT_SUCCESS;
}
