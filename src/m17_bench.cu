#include "cuda_check.hpp"
#include "matmul.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int N = 1024;

using BenchFn = float (*)(
    const float*, const float*, float*,
    int, int, int, int, int);

struct Candidate {
    const char* short_name;
    const char* long_name;
    BenchFn fn;
};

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

void fill_random(std::vector<float>& x, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : x) {
        v = dist(rng);
    }
}

double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());

    const std::size_t n = x.size();
    if (n & 1U) {
        return x[n / 2];
    }

    return 0.5 * (x[n / 2 - 1] + x[n / 2]);
}

double mean(const std::vector<double>& x) {
    return std::accumulate(x.begin(), x.end(), 0.0) /
           static_cast<double>(x.size());
}

double to_gflops(float ms) {
    const double ops =
        2.0 * static_cast<double>(N) *
        static_cast<double>(N) *
        static_cast<double>(N);

    return ops / (static_cast<double>(ms) * 1.0e6);
}

bool verify(
    const Candidate& candidate,
    const float* d_a,
    const float* d_b,
    float* d_c,
    const std::vector<float>& reference) {

    (void)candidate.fn(
        d_a, d_b, d_c,
        N, N, N,
        1, 1);

    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(reference.size());

    CUDA_CHECK(cudaMemcpy(
        got.data(),
        d_c,
        got.size() * sizeof(float),
        cudaMemcpyDeviceToHost));

    std::size_t bad = 0;
    const bool ok = allclose(
        reference, got,
        1e-3f, 1e-3f,
        &bad);

    std::cout
        << "Correctness "
        << candidate.long_name
        << ": "
        << (ok ? "PASS" : "FAIL");

    if (!ok) {
        std::cout << " (first bad index " << bad << ")";
    }

    std::cout << "\n";
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);

    const std::array<Candidate, 3> candidates{{
        {
            "M13",
            "M13 generic full-unroll",
            benchmark_matmul_grid_balanced_k16_cuda
        },
        {
            "SFull",
            "M17 specialized full-unroll",
            benchmark_matmul_m17_1024_full_cuda
        },
        {
            "SU8",
            "M17 specialized unroll8",
            benchmark_matmul_m17_1024_unroll8_cuda
        },
    }};

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    std::cout
        << "Milestone 17 controlled 3-way benchmark\n"
        << "GPU: " << prop.name << "\n"
        << "Matrix: 1024x1024 * 1024x1024\n"
        << "Warmup/call: " << args.warmup << "\n"
        << "Timed iterations/call: " << args.iterations << "\n"
        << "Rounds: " << args.rounds << "\n\n";

    const std::size_t elements =
        static_cast<std::size_t>(N) *
        static_cast<std::size_t>(N);

    std::vector<float> h_a(elements);
    std::vector<float> h_b(elements);
    std::vector<float> h_reference(elements);

    fill_random(h_a, 20260809U);
    fill_random(h_b, 20260810U);

    std::cout << "Building CPU correctness reference...\n";

    matmul_cpu(
        h_a.data(),
        h_b.data(),
        h_reference.data(),
        N, N, N);

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;

    CUDA_CHECK(cudaMalloc(&d_a, elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, elements * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        d_a,
        h_a.data(),
        elements * sizeof(float),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_b,
        h_b.data(),
        elements * sizeof(float),
        cudaMemcpyHostToDevice));

    for (const Candidate& candidate : candidates) {
        if (!verify(
                candidate,
                d_a, d_b, d_c,
                h_reference)) {

            std::cerr
                << "Correctness failure; "
                << "controlled benchmark aborted.\n";

            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);

            return EXIT_FAILURE;
        }
    }

    // Precondition every implementation before measured rounds.
    for (const Candidate& candidate : candidates) {
        (void)candidate.fn(
            d_a, d_b, d_c,
            N, N, N,
            10, 30);
    }

    // All six permutations. Repeating the sequence balances each
    // implementation's first/middle/last position.
    const std::array<std::array<int, 3>, 6> orders{{
        {{0, 1, 2}},
        {{1, 2, 0}},
        {{2, 0, 1}},
        {{0, 2, 1}},
        {{2, 1, 0}},
        {{1, 0, 2}},
    }};

    std::array<std::vector<double>, 3> perf;
    std::vector<double> full_ratios;
    std::vector<double> u8_ratios;

    int full_wins = 0;
    int u8_wins = 0;

    std::cout
        << "\n"
        << std::left
        << std::setw(7)  << "Round"
        << std::setw(20) << "Order"
        << std::setw(14) << "M13"
        << std::setw(14) << "SFull"
        << std::setw(14) << "SU8"
        << std::setw(14) << "Full delta"
        << "U8 delta\n";

    for (int r = 0; r < args.rounds; ++r) {
        std::array<double, 3> round_g{};

        const auto& order =
            orders[static_cast<std::size_t>(r) % orders.size()];

        for (int idx : order) {
            const Candidate& candidate =
                candidates[static_cast<std::size_t>(idx)];

            const float ms = candidate.fn(
                d_a, d_b, d_c,
                N, N, N,
                args.warmup,
                args.iterations);

            round_g[static_cast<std::size_t>(idx)] =
                to_gflops(ms);
        }

        for (std::size_t i = 0; i < 3; ++i) {
            perf[i].push_back(round_g[i]);
        }

        const double full_ratio =
            round_g[1] / round_g[0];

        const double u8_ratio =
            round_g[2] / round_g[0];

        full_ratios.push_back(full_ratio);
        u8_ratios.push_back(u8_ratio);

        if (round_g[1] > round_g[0]) {
            ++full_wins;
        }

        if (round_g[2] > round_g[0]) {
            ++u8_wins;
        }

        const std::string order_text =
            std::string(candidates[order[0]].short_name) + ">" +
            candidates[order[1]].short_name + ">" +
            candidates[order[2]].short_name;

        const double full_delta =
            (full_ratio - 1.0) * 100.0;

        const double u8_delta =
            (u8_ratio - 1.0) * 100.0;

        std::cout
            << std::left
            << std::setw(7)  << (r + 1)
            << std::setw(20) << order_text
            << std::fixed << std::setprecision(2)
            << std::setw(14) << round_g[0]
            << std::setw(14) << round_g[1]
            << std::setw(14) << round_g[2]
            << std::showpos
            << std::setw(13) << full_delta
            << "% "
            << u8_delta
            << "%"
            << std::noshowpos
            << "\n";
    }

    const double full_median_ratio =
        median(full_ratios);

    const double u8_median_ratio =
        median(u8_ratios);

    std::cout
        << "\n=== M17 CONTROLLED SUMMARY ===\n"
        << std::fixed << std::setprecision(2)
        << "M13 median:            "
        << median(perf[0]) << " GFLOP/s\n"
        << "M17 full median:       "
        << median(perf[1]) << " GFLOP/s\n"
        << "M17 unroll8 median:    "
        << median(perf[2]) << " GFLOP/s\n"
        << "M13 mean:              "
        << mean(perf[0]) << " GFLOP/s\n"
        << "M17 full mean:         "
        << mean(perf[1]) << " GFLOP/s\n"
        << "M17 unroll8 mean:      "
        << mean(perf[2]) << " GFLOP/s\n"
        << "M17 full wins vs M13:  "
        << full_wins << "/" << args.rounds << "\n"
        << "M17 U8 wins vs M13:    "
        << u8_wins << "/" << args.rounds << "\n"
        << "Full median paired:    "
        << ((full_median_ratio - 1.0) * 100.0)
        << "%\n"
        << "U8 median paired:      "
        << ((u8_median_ratio - 1.0) * 100.0)
        << "%\n";

    // At least 2/3 of rounds and >=1% paired median improvement.
    const int required_wins =
        (args.rounds * 2 + 2) / 3;

    const bool full_accept =
        full_wins >= required_wins &&
        full_median_ratio >= 1.01;

    const bool u8_accept =
        u8_wins >= required_wins &&
        u8_median_ratio >= 1.01;

    std::cout << "\nDecision: ";

    if (!full_accept && !u8_accept) {
        std::cout
            << "KEEP M13. No specialized variant "
            << "cleared the repeatability bar.\n";
    } else if (full_accept && !u8_accept) {
        std::cout
            << "PROMOTE M17 FULL.\n";
    } else if (!full_accept && u8_accept) {
        std::cout
            << "PROMOTE M17 UNROLL8.\n";
    } else if (full_median_ratio >= u8_median_ratio) {
        std::cout
            << "PROMOTE M17 FULL. "
            << "Both passed; full has the stronger paired median.\n";
    } else {
        std::cout
            << "PROMOTE M17 UNROLL8. "
            << "Both passed; unroll8 has the stronger paired median.\n";
    }

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

    return EXIT_SUCCESS;
}
