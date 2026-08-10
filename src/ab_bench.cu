#include "cuda_check.hpp"
#include "matmul.hpp"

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

struct Args {
    int size = 1024;
    int warmup = 20;
    int iterations = 200;
    int rounds = 10;
};

void usage(const char* p) {
    std::cout
        << "Usage: " << p
        << " [--size N] [--warmup N] [--iterations N] [--rounds N]\n";
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string t = argv[i];
        auto value = [&](const char* flag) {
            if (i + 1 >= argc) {
                std::cerr << "Missing value after " << flag << "\n";
                std::exit(EXIT_FAILURE);
            }
            return std::stoi(argv[++i]);
        };

        if (t == "--size") a.size = value("--size");
        else if (t == "--warmup") a.warmup = value("--warmup");
        else if (t == "--iterations") a.iterations = value("--iterations");
        else if (t == "--rounds") a.rounds = value("--rounds");
        else if (t == "--help" || t == "-h") {
            usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else {
            std::cerr << "Unknown argument: " << t << "\n";
            usage(argv[0]);
            std::exit(EXIT_FAILURE);
        }
    }

    if (a.size <= 0 || a.warmup < 0 ||
        a.iterations <= 0 || a.rounds <= 0) {
        std::cerr << "Invalid arguments.\n";
        std::exit(EXIT_FAILURE);
    }
    return a;
}

void fill_random(std::vector<float>& x) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : x) v = dist(rng);
}

double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());
    const std::size_t n = x.size();
    if (n & 1U) return x[n / 2];
    return 0.5 * (x[n / 2 - 1] + x[n / 2]);
}

double mean(const std::vector<double>& x) {
    return std::accumulate(x.begin(), x.end(), 0.0) /
           static_cast<double>(x.size());
}

double gflops_for(int n, float ms) {
    const double ops =
        2.0 * static_cast<double>(n) *
        static_cast<double>(n) *
        static_cast<double>(n);
    return ops / (static_cast<double>(ms) * 1.0e6);
}

bool verify_one(
    const char* name,
    float (*fn)(const float*, const float*, float*,
                int, int, int, int, int),
    const float* d_a,
    const float* d_b,
    float* d_c,
    const std::vector<float>& reference,
    int n) {

    (void)fn(d_a, d_b, d_c, n, n, n, 1, 1);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(reference.size());
    CUDA_CHECK(cudaMemcpy(
        got.data(), d_c,
        got.size() * sizeof(float),
        cudaMemcpyDeviceToHost));

    std::size_t bad = 0;
    const bool ok = allclose(reference, got, 1e-3f, 1e-3f, &bad);

    std::cout << "Correctness " << name << ": "
              << (ok ? "PASS" : "FAIL");
    if (!ok) std::cout << " (first bad index " << bad << ")";
    std::cout << "\n";
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    const int n = args.size;

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    std::cout
        << "Controlled M13 vs M16-unroll8 A/B benchmark\n"
        << "GPU: " << prop.name << "\n"
        << "Matrix: " << n << "x" << n << " * "
        << n << "x" << n << "\n"
        << "Warmup/call: " << args.warmup << "\n"
        << "Timed iterations/call: " << args.iterations << "\n"
        << "Rounds: " << args.rounds << "\n\n";

    const std::size_t elements =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(n);

    std::vector<float> h_a(elements);
    std::vector<float> h_b(elements);
    std::vector<float> h_ref(elements);

    fill_random(h_a);
    fill_random(h_b);

    std::cout << "Building CPU correctness reference...\n";
    matmul_cpu(
        h_a.data(), h_b.data(), h_ref.data(),
        n, n, n);

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;

    CUDA_CHECK(cudaMalloc(&d_a, elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, elements * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        d_a, h_a.data(), elements * sizeof(float),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        d_b, h_b.data(), elements * sizeof(float),
        cudaMemcpyHostToDevice));

    const bool m13_ok = verify_one(
        "M13 full-unroll",
        benchmark_matmul_grid_balanced_k16_cuda,
        d_a, d_b, d_c, h_ref, n);

    const bool u8_ok = verify_one(
        "M16 unroll8",
        benchmark_matmul_grid_balanced_k16_unroll8_cuda,
        d_a, d_b, d_c, h_ref, n);

    if (!m13_ok || !u8_ok) {
        std::cerr << "Correctness failure; refusing to benchmark.\n";
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        return EXIT_FAILURE;
    }

    // Extra preconditioning so the measured A/B rounds begin after both
    // implementations have already run on the GPU.
    (void)benchmark_matmul_grid_balanced_k16_cuda(
        d_a, d_b, d_c, n, n, n, 10, 20);
    (void)benchmark_matmul_grid_balanced_k16_unroll8_cuda(
        d_a, d_b, d_c, n, n, n, 10, 20);

    std::vector<double> m13_g;
    std::vector<double> u8_g;
    std::vector<double> ratios;
    int u8_wins = 0;

    std::cout << "\n"
              << std::left
              << std::setw(8)  << "Round"
              << std::setw(14) << "Order"
              << std::setw(16) << "M13 GFLOP/s"
              << std::setw(16) << "U8 GFLOP/s"
              << "U8 delta\n";

    for (int r = 0; r < args.rounds; ++r) {
        float m13_ms = 0.0f;
        float u8_ms = 0.0f;

        // ABBA-like alternation across rounds:
        // even: M13 -> U8
        // odd:  U8  -> M13
        if ((r & 1) == 0) {
            m13_ms = benchmark_matmul_grid_balanced_k16_cuda(
                d_a, d_b, d_c, n, n, n,
                args.warmup, args.iterations);
            u8_ms = benchmark_matmul_grid_balanced_k16_unroll8_cuda(
                d_a, d_b, d_c, n, n, n,
                args.warmup, args.iterations);
        } else {
            u8_ms = benchmark_matmul_grid_balanced_k16_unroll8_cuda(
                d_a, d_b, d_c, n, n, n,
                args.warmup, args.iterations);
            m13_ms = benchmark_matmul_grid_balanced_k16_cuda(
                d_a, d_b, d_c, n, n, n,
                args.warmup, args.iterations);
        }

        const double mg = gflops_for(n, m13_ms);
        const double ug = gflops_for(n, u8_ms);
        const double ratio = ug / mg;
        const double delta = (ratio - 1.0) * 100.0;

        m13_g.push_back(mg);
        u8_g.push_back(ug);
        ratios.push_back(ratio);
        if (ug > mg) ++u8_wins;

        std::cout
            << std::left
            << std::setw(8) << (r + 1)
            << std::setw(14) << (((r & 1) == 0) ? "M13 -> U8" : "U8 -> M13")
            << std::fixed << std::setprecision(2)
            << std::setw(16) << mg
            << std::setw(16) << ug
            << (delta >= 0.0 ? "+" : "")
            << delta << "%\n";
    }

    const double median_ratio = median(ratios);
    const double mean_ratio = mean(ratios);

    std::cout
        << "\n=== Controlled summary ===\n"
        << std::fixed << std::setprecision(2)
        << "M13 median: " << median(m13_g) << " GFLOP/s\n"
        << "U8 median:  " << median(u8_g) << " GFLOP/s\n"
        << "M13 mean:   " << mean(m13_g) << " GFLOP/s\n"
        << "U8 mean:    " << mean(u8_g) << " GFLOP/s\n"
        << "U8 wins:    " << u8_wins << "/" << args.rounds << "\n"
        << "Median paired delta: "
        << ((median_ratio - 1.0) * 100.0) << "%\n"
        << "Mean paired delta:   "
        << ((mean_ratio - 1.0) * 100.0) << "%\n\n";

    std::cout << "Decision guide:\n";
    if (u8_wins >= (args.rounds * 7 + 9) / 10 &&
        median_ratio >= 1.01) {
        std::cout
            << "ACCEPT U8: repeatable >=1% median advantage.\n";
    } else if (u8_wins <= args.rounds / 3 &&
               median_ratio <= 0.99) {
        std::cout
            << "KEEP M13: U8 shows a repeatable regression.\n";
    } else {
        std::cout
            << "TREAT AS TIE: difference is not robust enough yet.\n";
    }

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return EXIT_SUCCESS;
}
