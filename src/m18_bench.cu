#include "benchmark_validation.hpp"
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

struct Args {
    int warmup = 20;
    int iterations = 200;
    int rounds = 10;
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

        if (s == "--warmup") {
            a.warmup = next_int("--warmup");
        } else if (s == "--iterations") {
            a.iterations = next_int("--iterations");
        } else if (s == "--rounds") {
            a.rounds = next_int("--rounds");
        } else if (s == "--help" || s == "-h") {
            std::cout
                << "Usage: " << argv[0]
                << " [--warmup N] [--iterations N] [--rounds N]\n";
            std::exit(EXIT_SUCCESS);
        } else {
            std::cerr << "Unknown argument: " << s << "\n";
            std::exit(EXIT_FAILURE);
        }
    }

    if (a.warmup < 0 || a.iterations <= 0 || a.rounds <= 0) {
        std::cerr << "Invalid arguments.\n";
        std::exit(EXIT_FAILURE);
    }

    return a;
}

// Values are integer multiples of 1/8 in [-1, 1]. These are exactly
// representable in both FP32 and FP16, so M17 and M18 receive mathematically
// identical input values. This isolates the compute-precision/algorithm
// difference instead of adding host conversion error to the comparison.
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

    const std::size_t count = values.size();
    if (count & 1U) {
        return values[count / 2];
    }

    return 0.5 * (values[count / 2 - 1] + values[count / 2]);
}

double mean(const std::vector<double>& values) {
    return std::accumulate(values.begin(), values.end(), 0.0) /
           static_cast<double>(values.size());
}

double to_gflops(float ms) {
    const double ops =
        2.0 * static_cast<double>(N) *
        static_cast<double>(N) *
        static_cast<double>(N);

    return ops / (static_cast<double>(ms) * 1.0e6);
}

bool check_result(
    const char* name,
    const std::vector<float>& reference,
    const std::vector<float>& actual,
    float atol,
    float rtol) {

    if (reference.size() != actual.size()) {
        std::cout << "Correctness " << name << ": FAIL (size mismatch)\n";
        return false;
    }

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

    std::cout
        << "Correctness " << name << ": "
        << (ok ? "PASS" : "FAIL")
        << "  max_abs_error=" << max_abs;

    if (!ok) {
        std::cout << "  first_bad=" << first_bad;
    }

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
        << "Milestone 18: first Tensor Core / WMMA GEMM\n"
        << "GPU: " << prop.name << "\n"
        << "Compute capability: " << prop.major << "." << prop.minor << "\n"
        << "Matrix: 1024x1024 * 1024x1024\n"
        << "M17: FP32 input -> FP32 accumulation/output\n"
        << "M18: FP16 input -> Tensor Core -> FP32 accumulation/output\n"
        << "WMMA tile: 16x16x16\n"
        << "Warps/block: 8 (2x4 warp tiles = 32x64 output block)\n"
        << "Grid: 16x32 = 512 blocks\n"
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

    fill_exact_half_values(h_a, h_a_half, 18001U);
    fill_exact_half_values(h_b, h_b_half, 18002U);

    std::cout << "Building CPU FP32 reference from exactly representable inputs...\n";
    matmul_cpu(
        h_a.data(), h_b.data(), h_reference.data(),
        N, N, N);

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

    CUDA_CHECK(cudaMemcpy(
        d_a, h_a.data(), elements * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        d_b, h_b.data(), elements * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        d_a_half, h_a_half.data(), elements * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        d_b_half, h_b_half.data(), elements * sizeof(__half), cudaMemcpyHostToDevice));

    // Correctness: final M17 baseline.
    (void)benchmark_matmul_m17_1024_full_cuda(
        d_a, d_b, d_c,
        N, N, N,
        1, 1);

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(
        h_output.data(), d_c, elements * sizeof(float), cudaMemcpyDeviceToHost));

    const bool m17_ok = check_result(
        "M17 FP32",
        h_reference,
        h_output,
        1e-3f,
        1e-3f);

    // Correctness: first WMMA implementation. Slightly wider tolerance is
    // intentional because FP16 products/Tensor Core accumulation can differ
    // from the scalar FP32 reference even when inputs are exactly representable.
    (void)benchmark_wmma_m18_cuda(
        d_a_half, d_b_half, d_c,
        N, N, N,
        1, 1);

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(
        h_output.data(), d_c, elements * sizeof(float), cudaMemcpyDeviceToHost));

    const bool m18_ok = check_result(
        "M18 WMMA FP16->FP32",
        h_reference,
        h_output,
        5e-2f,
        2e-3f);

    if (!m17_ok || !m18_ok) {
        std::cerr << "Correctness failed; refusing to benchmark.\n";
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_a_half);
        cudaFree(d_b_half);
        cudaFree(d_c);
        return EXIT_FAILURE;
    }

    // Precondition both paths before measured rounds.
    (void)benchmark_matmul_m17_1024_full_cuda(
        d_a, d_b, d_c,
        N, N, N,
        10, 30);

    (void)benchmark_wmma_m18_cuda(
        d_a_half, d_b_half, d_c,
        N, N, N,
        10, 30);

    std::vector<double> m17_perf;
    std::vector<double> m18_perf;
    std::vector<double> speedups;
    int m18_wins = 0;

    std::cout
        << "\n"
        << std::left
        << std::setw(7)  << "Round"
        << std::setw(15) << "Order"
        << std::setw(18) << "M17 GFLOP/s"
        << std::setw(18) << "M18 GFLOP/s"
        << "M18 speedup\n";

    for (int round = 0; round < args.rounds; ++round) {
        float m17_ms = 0.0f;
        float m18_ms = 0.0f;

        if ((round & 1) == 0) {
            m17_ms = benchmark_matmul_m17_1024_full_cuda(
                d_a, d_b, d_c,
                N, N, N,
                args.warmup, args.iterations);

            m18_ms = benchmark_wmma_m18_cuda(
                d_a_half, d_b_half, d_c,
                N, N, N,
                args.warmup, args.iterations);
        } else {
            m18_ms = benchmark_wmma_m18_cuda(
                d_a_half, d_b_half, d_c,
                N, N, N,
                args.warmup, args.iterations);

            m17_ms = benchmark_matmul_m17_1024_full_cuda(
                d_a, d_b, d_c,
                N, N, N,
                args.warmup, args.iterations);
        }

        const double m17_g = to_gflops(m17_ms);
        const double m18_g = to_gflops(m18_ms);
        const double speedup = m18_g / m17_g;

        m17_perf.push_back(m17_g);
        m18_perf.push_back(m18_g);
        speedups.push_back(speedup);

        if (m18_g > m17_g) {
            ++m18_wins;
        }

        std::cout
            << std::left
            << std::setw(7) << (round + 1)
            << std::setw(15) << (((round & 1) == 0) ? "M17 -> M18" : "M18 -> M17")
            << std::fixed << std::setprecision(2)
            << std::setw(18) << m17_g
            << std::setw(18) << m18_g
            << speedup << "x\n";
    }

    std::cout
        << "\n=== M18 CONTROLLED SUMMARY ===\n"
        << std::fixed << std::setprecision(2)
        << "M17 FP32 median:          " << median(m17_perf) << " GFLOP/s\n"
        << "M18 WMMA median:          " << median(m18_perf) << " GFLOP/s\n"
        << "M17 FP32 mean:            " << mean(m17_perf) << " GFLOP/s\n"
        << "M18 WMMA mean:            " << mean(m18_perf) << " GFLOP/s\n"
        << "M18 wins:                 " << m18_wins << "/" << args.rounds << "\n"
        << "Median Tensor Core speedup: " << median(speedups) << "x\n"
        << "Mean Tensor Core speedup:   " << mean(speedups) << "x\n\n"
        << "Interpretation: M18 is a correctness-first direct-global-memory WMMA baseline.\n"
        << "It is not expected to match an optimized cuBLAS Tensor Core GEMM yet.\n";

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_a_half));
    CUDA_CHECK(cudaFree(d_b_half));
    CUDA_CHECK(cudaFree(d_c));

    return EXIT_SUCCESS;
}
