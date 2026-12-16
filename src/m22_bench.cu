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
    int rounds = 16;
};

Args parse_args(
    int argc,
    char** argv) {

    Args a;

    for (int i = 1;
         i < argc;
         ++i) {

        const std::string s =
            argv[i];

        auto next_int =
            [&](const char* flag) {

                if (i + 1 >= argc) {
                    std::cerr
                        << "Missing value after "
                        << flag
                        << "\n";

                    std::exit(
                        EXIT_FAILURE);
                }

                return std::stoi(
                    argv[++i]);
            };

        if (s == "--warmup") {
            a.warmup =
                next_int("--warmup");
        } else if (
            s == "--iterations") {

            a.iterations =
                next_int(
                    "--iterations");
        } else if (
            s == "--rounds") {

            a.rounds =
                next_int(
                    "--rounds");
        } else if (
            s == "--help" ||
            s == "-h") {

            std::cout
                << "Usage: "
                << argv[0]
                << " [--warmup N]"
                << " [--iterations N]"
                << " [--rounds N]\n";

            std::exit(
                EXIT_SUCCESS);
        } else {
            std::cerr
                << "Unknown argument: "
                << s
                << "\n";

            std::exit(
                EXIT_FAILURE);
        }
    }

    if (a.warmup < 0 ||
        a.iterations <= 0 ||
        a.rounds <= 0) {

        std::cerr
            << "Invalid arguments.\n";

        std::exit(
            EXIT_FAILURE);
    }

    return a;
}

void fill_exact_half_values(
    std::vector<float>& fp32,
    std::vector<__half>& fp16,
    unsigned seed) {

    std::mt19937 rng(seed);

    std::uniform_int_distribution<int>
        dist(-8, 8);

    for (std::size_t i = 0;
         i < fp32.size();
         ++i) {

        const float value =
            static_cast<float>(
                dist(rng)) *
            0.125f;

        fp32[i] = value;
        fp16[i] =
            __float2half_rn(value);
    }
}

double median(
    std::vector<double> values) {

    std::sort(
        values.begin(),
        values.end());

    const std::size_t n =
        values.size();

    if (n & 1U) {
        return values[n / 2];
    }

    return 0.5 *
        (values[n / 2 - 1] +
         values[n / 2]);
}

double mean(
    const std::vector<double>& values) {

    return std::accumulate(
        values.begin(),
        values.end(),
        0.0) /
        static_cast<double>(
            values.size());
}

double to_gflops(float ms) {
    const double ops =
        2.0 *
        static_cast<double>(N) *
        static_cast<double>(N) *
        static_cast<double>(N);

    return ops /
        (static_cast<double>(ms) *
         1.0e6);
}

bool check_result(
    const char* name,
    const std::vector<float>& reference,
    const std::vector<float>& actual,
    float atol,
    float rtol) {

    float max_abs = 0.0f;

    std::size_t first_bad =
        reference.size();

    for (std::size_t i = 0;
         i < reference.size();
         ++i) {

        const float diff =
            std::abs(
                reference[i] -
                actual[i]);

        max_abs =
            std::max(
                max_abs,
                diff);

        const float limit =
            atol +
            rtol *
            std::abs(
                reference[i]);

        if (!benchmark_error_within_tolerance(diff, limit) &&
            first_bad ==
                reference.size()) {

            first_bad = i;
        }
    }

    const bool ok =
        first_bad ==
        reference.size();

    std::cout
        << "Correctness "
        << name
        << ": "
        << (ok ? "PASS" : "FAIL")
        << "  max_abs_error="
        << max_abs;

    if (!ok) {
        std::cout
            << "  first_bad="
            << first_bad;
    }

    std::cout << "\n";
    return ok;
}

}  // namespace

int main(
    int argc,
    char** argv) {

    const Args args =
        parse_args(argc, argv);

    int device = 0;
    CUDA_CHECK(
        cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(
        cudaGetDeviceProperties(
            &prop,
            device));

    std::cout
        << "Milestone 22: final Tensor Core tuning\n"
        << "GPU: "
        << prop.name
        << "\n"
        << "Compute capability: "
        << prop.major
        << "."
        << prop.minor
        << "\n"
        << "Matrix: 1024x1024 * 1024x1024\n"
        << "M21: 64x128 pair-2, 512 threads, 128 blocks\n"
        << "M22 grid64: 64x64 pair-2, 256 threads, 256 blocks\n"
        << "M22 quad4: 64x128, 256 threads, 32x32 output/warp\n"
        << "cuBLAS: FP16 Tensor Core reference\n"
        << "Warmup/call: "
        << args.warmup
        << "\n"
        << "Timed iterations/call: "
        << args.iterations
        << "\n"
        << "Rounds: "
        << args.rounds
        << "\n\n";

    if (prop.major < 7) {
        std::cerr
            << "WMMA requires compute capability 7.0+.\n";

        return EXIT_FAILURE;
    }

    const std::size_t elements =
        static_cast<std::size_t>(N) *
        static_cast<std::size_t>(N);

    std::vector<float> h_a(elements);
    std::vector<float> h_b(elements);
    std::vector<__half> h_a_half(elements);
    std::vector<__half> h_b_half(elements);
    std::vector<float> h_reference(elements);
    std::vector<float> h_output(elements);

    fill_exact_half_values(
        h_a,
        h_a_half,
        22001U);

    fill_exact_half_values(
        h_b,
        h_b_half,
        22002U);

    std::cout
        << "Building CPU FP32 reference from exactly representable inputs...\n";

    matmul_cpu(
        h_a.data(),
        h_b.data(),
        h_reference.data(),
        N, N, N);

    __half* d_a_half = nullptr;
    __half* d_b_half = nullptr;
    float* d_c = nullptr;

    CUDA_CHECK(
        cudaMalloc(
            &d_a_half,
            elements *
            sizeof(__half)));

    CUDA_CHECK(
        cudaMalloc(
            &d_b_half,
            elements *
            sizeof(__half)));

    CUDA_CHECK(
        cudaMalloc(
            &d_c,
            elements *
            sizeof(float)));

    CUDA_CHECK(
        cudaMemcpy(
            d_a_half,
            h_a_half.data(),
            elements *
            sizeof(__half),
            cudaMemcpyHostToDevice));

    CUDA_CHECK(
        cudaMemcpy(
            d_b_half,
            h_b_half.data(),
            elements *
            sizeof(__half),
            cudaMemcpyHostToDevice));

    auto verify =
        [&](const char* name,
            auto fn) {

            (void)fn(
                d_a_half,
                d_b_half,
                d_c,
                N, N, N,
                1, 1);

            CUDA_CHECK(
                cudaDeviceSynchronize());

            CUDA_CHECK(
                cudaMemcpy(
                    h_output.data(),
                    d_c,
                    elements *
                    sizeof(float),
                    cudaMemcpyDeviceToHost));

            return check_result(
                name,
                h_reference,
                h_output,
                5e-2f,
                2e-3f);
        };

    const bool m21_ok =
        verify(
            "M21 pair2",
            benchmark_wmma_m21_pair2_cuda);

    const bool grid64_ok =
        verify(
            "M22 grid64",
            benchmark_wmma_m22_grid64_cuda);

    const bool quad4_ok =
        verify(
            "M22 quad4",
            benchmark_wmma_m22_quad4_cuda);

    const bool cublas_ok =
        verify(
            "cuBLAS Tensor Core",
            benchmark_cublas_tensor_fp16_fp32);

    if (!m21_ok ||
        !grid64_ok ||
        !quad4_ok ||
        !cublas_ok) {

        std::cerr
            << "Correctness failed; "
            << "benchmark aborted.\n";

        cudaFree(d_a_half);
        cudaFree(d_b_half);
        cudaFree(d_c);

        return EXIT_FAILURE;
    }

    // Precondition all candidates.
    (void)benchmark_wmma_m21_pair2_cuda(
        d_a_half,
        d_b_half,
        d_c,
        N, N, N,
        10, 30);

    (void)benchmark_wmma_m22_grid64_cuda(
        d_a_half,
        d_b_half,
        d_c,
        N, N, N,
        10, 30);

    (void)benchmark_wmma_m22_quad4_cuda(
        d_a_half,
        d_b_half,
        d_c,
        N, N, N,
        10, 30);

    (void)benchmark_cublas_tensor_fp16_fp32(
        d_a_half,
        d_b_half,
        d_c,
        N, N, N,
        10, 30);

    // 0=M21, 1=grid64, 2=quad4, 3=cuBLAS.
    // Eight balanced orders. With 16 rounds each order is used twice.
    const std::array<
        std::array<int, 4>,
        8> orders{{
        {{0, 1, 2, 3}},
        {{1, 2, 3, 0}},
        {{2, 3, 0, 1}},
        {{3, 0, 1, 2}},
        {{3, 2, 1, 0}},
        {{2, 1, 0, 3}},
        {{1, 0, 3, 2}},
        {{0, 3, 2, 1}},
    }};

    std::array<
        std::vector<double>,
        4> perf;

    std::vector<double>
        grid64_vs_m21;

    std::vector<double>
        quad4_vs_m21;

    std::vector<double>
        grid64_vs_cublas;

    std::vector<double>
        quad4_vs_cublas;

    int grid64_wins_m21 = 0;
    int quad4_wins_m21 = 0;

    std::cout
        << "\n"
        << std::left
        << std::setw(7)  << "Round"
        << std::setw(28) << "Order"
        << std::setw(14) << "M21"
        << std::setw(14) << "grid64"
        << std::setw(14) << "quad4"
        << std::setw(14) << "cuBLAS"
        << std::setw(12) << "G64/M21"
        << "Q4/M21\n";

    for (int round = 0;
         round < args.rounds;
         ++round) {

        std::array<double, 4> g{};

        const auto& order =
            orders[
                static_cast<std::size_t>(
                    round) %
                orders.size()];

        for (int idx : order) {
            float ms = 0.0f;

            if (idx == 0) {
                ms =
                    benchmark_wmma_m21_pair2_cuda(
                        d_a_half,
                        d_b_half,
                        d_c,
                        N, N, N,
                        args.warmup,
                        args.iterations);
            } else if (idx == 1) {
                ms =
                    benchmark_wmma_m22_grid64_cuda(
                        d_a_half,
                        d_b_half,
                        d_c,
                        N, N, N,
                        args.warmup,
                        args.iterations);
            } else if (idx == 2) {
                ms =
                    benchmark_wmma_m22_quad4_cuda(
                        d_a_half,
                        d_b_half,
                        d_c,
                        N, N, N,
                        args.warmup,
                        args.iterations);
            } else {
                ms =
                    benchmark_cublas_tensor_fp16_fp32(
                        d_a_half,
                        d_b_half,
                        d_c,
                        N, N, N,
                        args.warmup,
                        args.iterations);
            }

            g[
                static_cast<std::size_t>(
                    idx)] =
                to_gflops(ms);
        }

        for (std::size_t i = 0;
             i < 4;
             ++i) {

            perf[i].push_back(
                g[i]);
        }

        const double rg =
            g[1] / g[0];

        const double rq =
            g[2] / g[0];

        grid64_vs_m21.push_back(rg);
        quad4_vs_m21.push_back(rq);

        grid64_vs_cublas.push_back(
            g[1] / g[3]);

        quad4_vs_cublas.push_back(
            g[2] / g[3]);

        if (g[1] > g[0]) {
            ++grid64_wins_m21;
        }

        if (g[2] > g[0]) {
            ++quad4_wins_m21;
        }

        const char* names[] = {
            "M21",
            "grid64",
            "quad4",
            "cuBLAS"
        };

        const std::string order_text =
            std::string(
                names[order[0]]) +
            ">" +
            names[order[1]] +
            ">" +
            names[order[2]] +
            ">" +
            names[order[3]];

        std::cout
            << std::left
            << std::setw(7)
            << (round + 1)
            << std::setw(28)
            << order_text
            << std::fixed
            << std::setprecision(2)
            << std::setw(14)
            << g[0]
            << std::setw(14)
            << g[1]
            << std::setw(14)
            << g[2]
            << std::setw(14)
            << g[3]
            << std::setw(12)
            << rg
            << rq
            << "x\n";
    }

    const double m21_med =
        median(perf[0]);

    const double grid64_med =
        median(perf[1]);

    const double quad4_med =
        median(perf[2]);

    const double cublas_med =
        median(perf[3]);

    const double grid64_ratio =
        median(grid64_vs_m21);

    const double quad4_ratio =
        median(quad4_vs_m21);

    const double grid64_cublas =
        median(grid64_vs_cublas);

    const double quad4_cublas =
        median(quad4_vs_cublas);

    const int required_wins =
        (args.rounds * 3 + 3) / 4;

    const bool grid64_promote =
        grid64_wins_m21 >=
            required_wins &&
        grid64_ratio >= 1.02;

    const bool quad4_promote =
        quad4_wins_m21 >=
            required_wins &&
        quad4_ratio >= 1.02;

    std::cout
        << "\n=== M22 FINAL TUNING SUMMARY ===\n"
        << std::fixed
        << std::setprecision(2)
        << "M21 median:                  "
        << m21_med
        << " GFLOP/s\n"
        << "M22 grid64 median:           "
        << grid64_med
        << " GFLOP/s\n"
        << "M22 quad4 median:            "
        << quad4_med
        << " GFLOP/s\n"
        << "cuBLAS Tensor Core median:   "
        << cublas_med
        << " GFLOP/s\n"
        << "M21 mean:                    "
        << mean(perf[0])
        << " GFLOP/s\n"
        << "M22 grid64 mean:             "
        << mean(perf[1])
        << " GFLOP/s\n"
        << "M22 quad4 mean:              "
        << mean(perf[2])
        << " GFLOP/s\n"
        << "cuBLAS Tensor Core mean:     "
        << mean(perf[3])
        << " GFLOP/s\n"
        << "grid64 wins vs M21:          "
        << grid64_wins_m21
        << "/"
        << args.rounds
        << "\n"
        << "quad4 wins vs M21:           "
        << quad4_wins_m21
        << "/"
        << args.rounds
        << "\n"
        << "Median grid64/M21:           "
        << grid64_ratio
        << "x\n"
        << "Median quad4/M21:            "
        << quad4_ratio
        << "x\n"
        << "Median grid64/cuBLAS:        "
        << grid64_cublas
        << "x ("
        << 100.0 *
            grid64_cublas
        << "%)\n"
        << "Median quad4/cuBLAS:         "
        << quad4_cublas
        << "x ("
        << 100.0 *
            quad4_cublas
        << "%)\n\n"
        << "Decision: ";

    if (!grid64_promote &&
        !quad4_promote) {

        std::cout
            << "KEEP M21 as final custom Tensor Core kernel.\n";
    } else if (
        grid64_promote &&
        !quad4_promote) {

        std::cout
            << "PROMOTE M22 grid64.\n";
    } else if (
        !grid64_promote &&
        quad4_promote) {

        std::cout
            << "PROMOTE M22 quad4.\n";
    } else if (
        grid64_ratio >=
        quad4_ratio) {

        std::cout
            << "PROMOTE M22 grid64. Both passed; grid64 has the stronger paired median.\n";
    } else {
        std::cout
            << "PROMOTE M22 quad4. Both passed; quad4 has the stronger paired median.\n";
    }

    CUDA_CHECK(
        cudaFree(d_a_half));

    CUDA_CHECK(
        cudaFree(d_b_half));

    CUDA_CHECK(
        cudaFree(d_c));

    return EXIT_SUCCESS;
}
