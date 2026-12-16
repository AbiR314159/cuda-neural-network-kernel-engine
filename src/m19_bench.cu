#include "benchmark_validation.hpp"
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
    std::vector<float>& f,
    std::vector<__half>& h,
    unsigned seed) {

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-8, 8);

    for (std::size_t i = 0; i < f.size(); ++i) {
        const float value = static_cast<float>(dist(rng)) * 0.125f;
        f[i] = value;
        h[i] = __float2half_rn(value);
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
        if (!benchmark_error_within_tolerance(diff, limit) && first_bad == reference.size()) {
            first_bad = i;
        }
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
        << "Milestone 19: shared-memory-staged WMMA GEMM\n"
        << "GPU: " << prop.name << "\n"
        << "Compute capability: " << prop.major << "." << prop.minor << "\n"
        << "Matrix: 1024x1024 * 1024x1024\n"
        << "M17: optimized CUDA-core FP32 baseline\n"
        << "M18: direct-global WMMA baseline\n"
        << "M19: K64 shared-memory-staged WMMA\n"
        << "M19 shared tiles: A=32x64, B=64x64, stride=72 half\n"
        << "M19 warps/block: 8; output block: 32x64\n"
        << "Warmup/call: " << args.warmup << "\n"
        << "Timed iterations/call: " << args.iterations << "\n"
        << "Rounds: " << args.rounds << "\n\n";

    if (prop.major < 7) {
        std::cerr << "WMMA requires compute capability 7.0+.\n";
        return EXIT_FAILURE;
    }

    const std::size_t elements =
        static_cast<std::size_t>(N) * static_cast<std::size_t>(N);

    std::vector<float> h_a(elements);
    std::vector<float> h_b(elements);
    std::vector<__half> h_a_half(elements);
    std::vector<__half> h_b_half(elements);
    std::vector<float> h_reference(elements);
    std::vector<float> h_output(elements);

    fill_exact_half_values(h_a, h_a_half, 19001U);
    fill_exact_half_values(h_b, h_b_half, 19002U);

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

    // Correctness M17.
    (void)benchmark_matmul_m17_1024_full_cuda(
        d_a, d_b, d_c, N, N, N, 1, 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_c, elements * sizeof(float), cudaMemcpyDeviceToHost));
    const bool m17_ok = check_result(
        "M17 FP32", h_reference, h_output, 1e-3f, 1e-3f);

    // Correctness M18.
    (void)benchmark_wmma_m18_cuda(
        d_a_half, d_b_half, d_c, N, N, N, 1, 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_c, elements * sizeof(float), cudaMemcpyDeviceToHost));
    const bool m18_ok = check_result(
        "M18 direct WMMA", h_reference, h_output, 5e-2f, 2e-3f);

    // Correctness M19.
    (void)benchmark_wmma_m19_shared_cuda(
        d_a_half, d_b_half, d_c, N, N, N, 1, 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_c, elements * sizeof(float), cudaMemcpyDeviceToHost));
    const bool m19_ok = check_result(
        "M19 shared WMMA", h_reference, h_output, 5e-2f, 2e-3f);

    if (!m17_ok || !m18_ok || !m19_ok) {
        std::cerr << "Correctness failed; refusing to benchmark.\n";
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_a_half); cudaFree(d_b_half); cudaFree(d_c);
        return EXIT_FAILURE;
    }

    // Precondition every path.
    (void)benchmark_matmul_m17_1024_full_cuda(
        d_a, d_b, d_c, N, N, N, 10, 30);
    (void)benchmark_wmma_m18_cuda(
        d_a_half, d_b_half, d_c, N, N, N, 10, 30);
    (void)benchmark_wmma_m19_shared_cuda(
        d_a_half, d_b_half, d_c, N, N, N, 10, 30);

    // All six permutations, repeated twice for 12 rounds.
    // 0=M17, 1=M18, 2=M19.
    const std::array<std::array<int, 3>, 6> orders{{
        {{0, 1, 2}},
        {{1, 2, 0}},
        {{2, 0, 1}},
        {{0, 2, 1}},
        {{2, 1, 0}},
        {{1, 0, 2}},
    }};

    std::array<std::vector<double>, 3> perf;
    std::vector<double> m19_vs_m17;
    std::vector<double> m19_vs_m18;
    int m19_wins_m17 = 0;
    int m19_wins_m18 = 0;

    std::cout << "\n"
              << std::left
              << std::setw(7) << "Round"
              << std::setw(17) << "Order"
              << std::setw(15) << "M17 GFLOP/s"
              << std::setw(15) << "M18 GFLOP/s"
              << std::setw(15) << "M19 GFLOP/s"
              << std::setw(14) << "M19/M17"
              << "M19/M18\n";

    for (int round = 0; round < args.rounds; ++round) {
        std::array<double, 3> g{};
        const auto& order = orders[static_cast<std::size_t>(round) % orders.size()];

        for (int idx : order) {
            float ms = 0.0f;
            if (idx == 0) {
                ms = benchmark_matmul_m17_1024_full_cuda(
                    d_a, d_b, d_c, N, N, N, args.warmup, args.iterations);
            } else if (idx == 1) {
                ms = benchmark_wmma_m18_cuda(
                    d_a_half, d_b_half, d_c, N, N, N, args.warmup, args.iterations);
            } else {
                ms = benchmark_wmma_m19_shared_cuda(
                    d_a_half, d_b_half, d_c, N, N, N, args.warmup, args.iterations);
            }
            g[static_cast<std::size_t>(idx)] = to_gflops(ms);
        }

        for (std::size_t i = 0; i < 3; ++i) perf[i].push_back(g[i]);

        const double r17 = g[2] / g[0];
        const double r18 = g[2] / g[1];
        m19_vs_m17.push_back(r17);
        m19_vs_m18.push_back(r18);
        if (g[2] > g[0]) ++m19_wins_m17;
        if (g[2] > g[1]) ++m19_wins_m18;

        const char* names[] = {"M17", "M18", "M19"};
        const std::string order_text =
            std::string(names[order[0]]) + ">" + names[order[1]] + ">" + names[order[2]];

        std::cout << std::left
                  << std::setw(7) << (round + 1)
                  << std::setw(17) << order_text
                  << std::fixed << std::setprecision(2)
                  << std::setw(15) << g[0]
                  << std::setw(15) << g[1]
                  << std::setw(15) << g[2]
                  << std::setw(14) << r17
                  << r18 << "x\n";
    }

    const double med17 = median(perf[0]);
    const double med18 = median(perf[1]);
    const double med19 = median(perf[2]);
    const double med_r17 = median(m19_vs_m17);
    const double med_r18 = median(m19_vs_m18);
    const int required_wins = (args.rounds * 2 + 2) / 3;
    const bool promote = m19_wins_m17 >= required_wins && med_r17 >= 1.02;

    std::cout << "\n=== M19 CONTROLLED SUMMARY ===\n"
              << std::fixed << std::setprecision(2)
              << "M17 FP32 median:          " << med17 << " GFLOP/s\n"
              << "M18 direct WMMA median:   " << med18 << " GFLOP/s\n"
              << "M19 shared WMMA median:   " << med19 << " GFLOP/s\n"
              << "M17 FP32 mean:            " << mean(perf[0]) << " GFLOP/s\n"
              << "M18 direct WMMA mean:     " << mean(perf[1]) << " GFLOP/s\n"
              << "M19 shared WMMA mean:     " << mean(perf[2]) << " GFLOP/s\n"
              << "M19 wins vs M17:          " << m19_wins_m17 << "/" << args.rounds << "\n"
              << "M19 wins vs M18:          " << m19_wins_m18 << "/" << args.rounds << "\n"
              << "Median M19/M17 speedup:   " << med_r17 << "x\n"
              << "Median M19/M18 speedup:   " << med_r18 << "x\n\n"
              << "Decision: "
              << (promote
                    ? "PROMOTE M19 shared-memory WMMA.\n"
                    : "DO NOT PROMOTE M19 yet; profile/tune before replacing M17.\n");

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_a_half));
    CUDA_CHECK(cudaFree(d_b_half));
    CUDA_CHECK(cudaFree(d_c));
    return EXIT_SUCCESS;
}
