#include "benchmark_validation.hpp"
#include "cublas_tensor.hpp"
#include "cuda_check.hpp"
#include "matmul.hpp"
#include "wmma_matmul.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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

struct Args {
    int warmup = 20;
    int iterations = 200;
    int rounds = 12;
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto next_int = [&](const char* flag) {
            if (i + 1 >= argc) {
                std::cerr << "Missing value after " << flag << "\n";
                std::exit(EXIT_FAILURE);
            }
            return std::stoi(argv[++i]);
        };
        if (s == "--warmup") a.warmup = next_int("--warmup");
        else if (s == "--iterations") a.iterations = next_int("--iterations");
        else if (s == "--rounds") a.rounds = next_int("--rounds");
        else if (s == "--help" || s == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--warmup N] [--iterations N] [--rounds N]\n";
            std::exit(EXIT_SUCCESS);
        } else {
            std::cerr << "Unknown argument: " << s << "\n";
            std::exit(EXIT_FAILURE);
        }
    }
    if (a.warmup < 0 || a.iterations <= 0 || a.rounds <= 0) {
        std::cerr << "Invalid benchmark arguments.\n";
        std::exit(EXIT_FAILURE);
    }
    return a;
}

void fill_exact_half_values(
    std::vector<float>& fp32,
    std::vector<__half>& fp16,
    unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-8, 8);
    for (std::size_t i = 0; i < fp32.size(); ++i) {
        const float value = static_cast<float>(dist(rng)) * 0.125f;
        fp32[i] = value;
        fp16[i] = __float2half_rn(value);
    }
}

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
    const double ops = 2.0 * static_cast<double>(N) * N * N;
    return ops / (static_cast<double>(ms) * 1.0e6);
}

bool check_result(
    const char* name,
    const std::vector<float>& reference,
    const std::vector<float>& actual,
    float atol,
    float rtol) {
    float max_abs = 0.0f;
    std::size_t first_bad = reference.size();
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const float diff = std::abs(reference[i] - actual[i]);
        max_abs = std::max(max_abs, diff);
        const float limit = atol + rtol * std::abs(reference[i]);
        if (!benchmark_error_within_tolerance(diff, limit) && first_bad == reference.size()) first_bad = i;
    }
    const bool ok = first_bad == reference.size();
    std::cout << "Correctness " << name << ": " << (ok ? "PASS" : "FAIL")
              << "  max_abs_error=" << max_abs;
    if (!ok) std::cout << "  first_bad=" << first_bad;
    std::cout << "\n";
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    std::cout
        << "Milestone 20: custom WMMA vs cuBLAS Tensor Core reference\n"
        << "GPU: " << prop.name << "\n"
        << "Compute capability: " << prop.major << "." << prop.minor << "\n"
        << "Matrix: 1024x1024 * 1024x1024\n"
        << "M17: optimized CUDA-core FP32\n"
        << "M19: custom shared-memory WMMA FP16->FP32\n"
        << "cuBLAS-TC: cublasGemmEx FP16 inputs, FP32 compute/output\n"
        << "Warmup/call: " << args.warmup << "\n"
        << "Timed iterations/call: " << args.iterations << "\n"
        << "Rounds: " << args.rounds << "\n\n";

    if (prop.major < 7) {
        std::cerr << "Tensor Core benchmark requires compute capability 7.0+.\n";
        return EXIT_FAILURE;
    }

    const std::size_t elements =
        static_cast<std::size_t>(N) * static_cast<std::size_t>(N);

    std::vector<float> h_a(elements), h_b(elements), h_reference(elements), h_output(elements);
    std::vector<__half> h_a_half(elements), h_b_half(elements);

    fill_exact_half_values(h_a, h_a_half, 20001U);
    fill_exact_half_values(h_b, h_b_half, 20002U);

    std::cout << "Building CPU FP32 reference from exactly representable inputs...\n";
    matmul_cpu(h_a.data(), h_b.data(), h_reference.data(), N, N, N);

    float* d_a = nullptr;
    float* d_b = nullptr;
    __half* d_a_half = nullptr;
    __half* d_b_half = nullptr;
    float* d_c = nullptr;

    CUDA_CHECK(cudaMalloc(&d_a, elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a_half, elements * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b_half, elements * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_c, elements * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), elements * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), elements * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_half, h_a_half.data(), elements * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_half, h_b_half.data(), elements * sizeof(__half), cudaMemcpyHostToDevice));

    (void)benchmark_matmul_m17_1024_full_cuda(d_a, d_b, d_c, N, N, N, 1, 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_c, elements * sizeof(float), cudaMemcpyDeviceToHost));
    const bool m17_ok = check_result("M17 FP32", h_reference, h_output, 1e-3f, 1e-3f);

    (void)benchmark_wmma_m19_shared_cuda(d_a_half, d_b_half, d_c, N, N, N, 1, 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_c, elements * sizeof(float), cudaMemcpyDeviceToHost));
    const bool m19_ok = check_result("M19 custom WMMA", h_reference, h_output, 5e-2f, 2e-3f);

    (void)benchmark_cublas_tensor_fp16_fp32(d_a_half, d_b_half, d_c, N, N, N, 1, 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_c, elements * sizeof(float), cudaMemcpyDeviceToHost));
    const bool cublas_ok = check_result("cuBLAS Tensor Core", h_reference, h_output, 5e-2f, 2e-3f);

    if (!m17_ok || !m19_ok || !cublas_ok) {
        std::cerr << "Correctness failed; refusing to benchmark.\n";
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_a_half); cudaFree(d_b_half); cudaFree(d_c);
        return EXIT_FAILURE;
    }

    (void)benchmark_matmul_m17_1024_full_cuda(d_a, d_b, d_c, N, N, N, 10, 30);
    (void)benchmark_wmma_m19_shared_cuda(d_a_half, d_b_half, d_c, N, N, N, 10, 30);
    (void)benchmark_cublas_tensor_fp16_fp32(d_a_half, d_b_half, d_c, N, N, N, 10, 30);

    const std::array<std::array<int, 3>, 6> orders{{
        {{0, 1, 2}}, {{1, 2, 0}}, {{2, 0, 1}},
        {{0, 2, 1}}, {{2, 1, 0}}, {{1, 0, 2}},
    }};

    std::array<std::vector<double>, 3> perf;
    std::vector<double> m19_vs_m17;
    std::vector<double> m19_vs_cublas;
    int m19_wins_m17 = 0;
    int m19_wins_cublas = 0;

    std::cout << "\n"
              << std::left
              << std::setw(7) << "Round"
              << std::setw(20) << "Order"
              << std::setw(16) << "M17 GFLOP/s"
              << std::setw(16) << "M19 GFLOP/s"
              << std::setw(18) << "cuBLAS GFLOP/s"
              << std::setw(13) << "M19/M17"
              << "M19/cuBLAS\n";

    for (int round = 0; round < args.rounds; ++round) {
        std::array<double, 3> g{};
        const auto& order = orders[static_cast<std::size_t>(round) % orders.size()];

        for (int idx : order) {
            float ms = 0.0f;
            if (idx == 0) {
                ms = benchmark_matmul_m17_1024_full_cuda(
                    d_a, d_b, d_c, N, N, N, args.warmup, args.iterations);
            } else if (idx == 1) {
                ms = benchmark_wmma_m19_shared_cuda(
                    d_a_half, d_b_half, d_c, N, N, N, args.warmup, args.iterations);
            } else {
                ms = benchmark_cublas_tensor_fp16_fp32(
                    d_a_half, d_b_half, d_c, N, N, N, args.warmup, args.iterations);
            }
            g[static_cast<std::size_t>(idx)] = to_gflops(ms);
        }

        for (std::size_t i = 0; i < 3; ++i) perf[i].push_back(g[i]);

        const double r17 = g[1] / g[0];
        const double rcublas = g[1] / g[2];
        m19_vs_m17.push_back(r17);
        m19_vs_cublas.push_back(rcublas);
        if (g[1] > g[0]) ++m19_wins_m17;
        if (g[1] > g[2]) ++m19_wins_cublas;

        const char* names[] = {"M17", "M19", "cuBLAS"};
        const std::string order_text =
            std::string(names[order[0]]) + ">" + names[order[1]] + ">" + names[order[2]];

        std::cout << std::left
                  << std::setw(7) << (round + 1)
                  << std::setw(20) << order_text
                  << std::fixed << std::setprecision(2)
                  << std::setw(16) << g[0]
                  << std::setw(16) << g[1]
                  << std::setw(18) << g[2]
                  << std::setw(13) << r17
                  << rcublas << "x\n";
    }

    const double med17 = median(perf[0]);
    const double med19 = median(perf[1]);
    const double med_cublas = median(perf[2]);
    const double med_r17 = median(m19_vs_m17);
    const double med_rcublas = median(m19_vs_cublas);

    std::cout << "\n=== M20 CONTROLLED SUMMARY ===\n"
              << std::fixed << std::setprecision(2)
              << "M17 FP32 median:             " << med17 << " GFLOP/s\n"
              << "M19 custom WMMA median:      " << med19 << " GFLOP/s\n"
              << "cuBLAS Tensor Core median:   " << med_cublas << " GFLOP/s\n"
              << "M17 FP32 mean:               " << mean(perf[0]) << " GFLOP/s\n"
              << "M19 custom WMMA mean:        " << mean(perf[1]) << " GFLOP/s\n"
              << "cuBLAS Tensor Core mean:     " << mean(perf[2]) << " GFLOP/s\n"
              << "M19 wins vs M17:             " << m19_wins_m17 << "/" << args.rounds << "\n"
              << "M19 wins vs cuBLAS:          " << m19_wins_cublas << "/" << args.rounds << "\n"
              << "Median M19/M17 speedup:      " << med_r17 << "x\n"
              << "Median M19/cuBLAS fraction:  " << med_rcublas << "x ("
              << (100.0 * med_rcublas) << "%)\n\n"
              << "Next: profile M19 shared WMMA and use the cuBLAS gap to guide the final tuning pass.\n";

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_a_half));
    CUDA_CHECK(cudaFree(d_b_half));
    CUDA_CHECK(cudaFree(d_c));
    return EXIT_SUCCESS;
}
