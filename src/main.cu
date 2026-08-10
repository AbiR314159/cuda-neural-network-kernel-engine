#include "cuda_check.hpp"
#include "matmul.hpp"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

struct Args {
    int size = 512;
    int warmup = 10;
    int iterations = 50;
};

struct KernelResult {
    std::string name;
    float ms = 0.0f;
    double gflops = 0.0;
    bool correct = false;
    std::size_t first_bad_index = 0;
    bool is_vendor = false;
};

void print_usage(const char* program) {
    std::cout << "Usage: " << program
              << " [--size N] [--warmup N] [--iterations N]\n";
}

Args parse_args(int argc, char** argv) {
    Args args;

    for (int i = 1; i < argc; ++i) {
        const std::string token = argv[i];

        auto require_value = [&](const char* flag) {
            if (i + 1 >= argc) {
                std::cerr << "Missing value after " << flag << '\n';
                print_usage(argv[0]);
                std::exit(EXIT_FAILURE);
            }
        };

        if (token == "--size") {
            require_value("--size");
            args.size = std::stoi(argv[++i]);
        } else if (token == "--warmup") {
            require_value("--warmup");
            args.warmup = std::stoi(argv[++i]);
        } else if (token == "--iterations") {
            require_value("--iterations");
            args.iterations = std::stoi(argv[++i]);
        } else if (token == "--help" || token == "-h") {
            print_usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else {
            std::cerr << "Unknown argument: " << token << '\n';
            print_usage(argv[0]);
            std::exit(EXIT_FAILURE);
        }
    }

    if (args.size <= 0 || args.warmup < 0 || args.iterations <= 0) {
        std::cerr << "Arguments must be positive (warmup may be zero).\n";
        std::exit(EXIT_FAILURE);
    }

    return args;
}

void fill_random(std::vector<float>& values, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& value : values) {
        value = dist(rng);
    }
}

cudaDeviceProp current_device_properties() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    return prop;
}

void print_device_info(const cudaDeviceProp& prop) {
    std::cout
        << "GPU: " << prop.name << '\n'
        << "Compute capability: "
        << prop.major << "." << prop.minor << '\n'
        << "Global memory: "
        << std::fixed << std::setprecision(2)
        << static_cast<double>(prop.totalGlobalMem)
             / (1024.0 * 1024.0 * 1024.0)
        << " GiB\n"
        << "Max threads/block: "
        << prop.maxThreadsPerBlock
        << "\n\n";
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);

    const int m = args.size;
    const int n = args.size;
    const int k = args.size;

    const cudaDeviceProp prop = current_device_properties();
    print_device_info(prop);

    if (prop.maxThreadsPerBlock < 1024) {
        std::cerr
            << "This sweep includes a 32x32 block (1024 threads), "
            << "but this GPU supports only "
            << prop.maxThreadsPerBlock
            << " threads/block.\n";
        return EXIT_FAILURE;
    }

    const std::size_t a_elements = static_cast<std::size_t>(m) * k;
    const std::size_t b_elements = static_cast<std::size_t>(k) * n;
    const std::size_t c_elements = static_cast<std::size_t>(m) * n;

    std::vector<float> h_a(a_elements);
    std::vector<float> h_b(b_elements);
    std::vector<float> h_cpu(c_elements);
    std::vector<float> h_gpu(c_elements);

    std::mt19937 rng(42);
    fill_random(h_a, rng);
    fill_random(h_b, rng);

    const auto cpu_start = std::chrono::steady_clock::now();
    matmul_cpu(h_a.data(), h_b.data(), h_cpu.data(), m, n, k);
    const auto cpu_stop = std::chrono::steady_clock::now();

    const double cpu_ms =
        std::chrono::duration<double, std::milli>(
            cpu_stop - cpu_start).count();

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;

    CUDA_CHECK(cudaMalloc(&d_a, a_elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, b_elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, c_elements * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        d_a, h_a.data(),
        a_elements * sizeof(float),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_b, h_b.data(),
        b_elements * sizeof(float),
        cudaMemcpyHostToDevice));

    const double operations =
        2.0 *
        static_cast<double>(m) *
        static_cast<double>(n) *
        static_cast<double>(k);

    const double cpu_gflops =
        operations / (cpu_ms * 1.0e6);

    std::vector<KernelResult> results;

    auto capture_result =
        [&](const std::string& name, float ms, bool is_vendor) {
            CUDA_CHECK(cudaMemcpy(
                h_gpu.data(), d_c,
                c_elements * sizeof(float),
                cudaMemcpyDeviceToHost));

            KernelResult result;
            result.name = name;
            result.ms = ms;
            result.gflops =
                operations / (static_cast<double>(ms) * 1.0e6);
            result.is_vendor = is_vendor;

            result.correct = allclose(
                h_cpu, h_gpu,
                5e-2f, 5e-3f,
                &result.first_bad_index);

            results.push_back(result);
        };

    capture_result(
        "Naive CUDA",
        benchmark_matmul_naive_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    for (int tile : std::array<int, 3>{8, 16, 32}) {
        capture_result(
            "Tiled " + std::to_string(tile) + "x" +
                std::to_string(tile),
            benchmark_matmul_tiled_cuda(
                d_a, d_b, d_c,
                m, n, k,
                tile,
                args.warmup,
                args.iterations),
            false);
    }

    capture_result(
        "Register tiled 64x64 (4x4/thread)",
        benchmark_matmul_register_tiled_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "Warp-coalesced 64x64 (8x2/thread)",
        benchmark_matmul_warp_coalesced_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "Warp-swizzled 64x64 (8x2/thread)",
        benchmark_matmul_warp_swizzled_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "Swizzled reg-budget 64x64 (8x2/thread)",
        benchmark_matmul_swizzled_regbudget_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "2D register tile 64x128 (8x4/thread)",
        benchmark_matmul_2d_register_tile_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "2D padded 64x128 (8x4/thread)",
        benchmark_matmul_2d_padded_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "2D padded reg-budget 64x128 (8x4/thread)",
        benchmark_matmul_2d_padded_regbudget_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "Grid-balanced padded 56x128 (8x4/thread)",
        benchmark_matmul_grid_balanced_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "Grid-balanced K16 56x128 (8x4/thread)",
        benchmark_matmul_grid_balanced_k16_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "Grid-balanced K16 scalar 56x128 (8x4/thread)",
        benchmark_matmul_grid_balanced_k16_scalar_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "Grid-balanced K16 relaxed 56x128 (8x4/thread)",
        benchmark_matmul_grid_balanced_k16_relaxed_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "Grid-balanced K16 unroll8 56x128 (8x4/thread)",
        benchmark_matmul_grid_balanced_k16_unroll8_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "Grid-balanced K16 unroll4 56x128 (8x4/thread)",
        benchmark_matmul_grid_balanced_k16_unroll4_cuda(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        false);

    capture_result(
        "cuBLAS SGEMM",
        benchmark_cublas_sgemm(
            d_a, d_b, d_c,
            m, n, k,
            args.warmup,
            args.iterations),
        true);

    std::cout
        << "Matrix: "
        << m << " x " << k
        << " * "
        << k << " x " << n
        << "\n\n";

    std::cout
        << "CPU reference\n"
        << "  Time:       "
        << std::fixed << std::setprecision(3)
        << cpu_ms << " ms\n"
        << "  Throughput: "
        << std::setprecision(2)
        << cpu_gflops << " GFLOP/s\n\n";

    const float naive_ms = results.front().ms;

    for (const KernelResult& result : results) {
        std::cout
            << result.name << '\n'
            << "  Time:       "
            << std::setprecision(3)
            << result.ms << " ms\n"
            << "  Throughput: "
            << std::setprecision(2)
            << result.gflops << " GFLOP/s\n"
            << "  vs naive:   "
            << (static_cast<double>(naive_ms) /
                static_cast<double>(result.ms))
            << "x\n"
            << "  Correctness: "
            << (result.correct ? "PASS" : "FAIL")
            << "\n\n";
    }

    const KernelResult* best_custom = nullptr;
    const KernelResult* cublas_result = nullptr;
    const KernelResult* best_overall = nullptr;

    for (const KernelResult& result : results) {
        if (best_overall == nullptr || result.ms < best_overall->ms) {
            best_overall = &result;
        }

        if (result.is_vendor) {
            cublas_result = &result;
        } else if (best_custom == nullptr || result.ms < best_custom->ms) {
            best_custom = &result;
        }
    }

    if (best_custom != nullptr) {
        std::cout
            << "Best custom kernel: "
            << best_custom->name
            << " at "
            << std::setprecision(2)
            << best_custom->gflops
            << " GFLOP/s\n";
    }

    if (cublas_result != nullptr && best_custom != nullptr) {
        const double pct_of_cublas =
            100.0 * best_custom->gflops / cublas_result->gflops;

        std::cout
            << "cuBLAS reference:   "
            << cublas_result->gflops
            << " GFLOP/s\n"
            << "Custom / cuBLAS:    "
            << pct_of_cublas
            << "% of cuBLAS throughput\n";
    }

    if (best_overall != nullptr) {
        std::cout
            << "Fastest overall:     "
            << best_overall->name
            << '\n';
    }

    bool all_correct = true;

    for (const KernelResult& result : results) {
        if (!result.correct) {
            all_correct = false;
            std::cerr
                << result.name
                << " first mismatch at index "
                << result.first_bad_index
                << '\n';
        }
    }

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

    return all_correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
