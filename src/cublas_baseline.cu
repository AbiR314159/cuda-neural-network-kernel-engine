#include "matmul.hpp"
#include "cuda_check.hpp"
#include "cublas_check.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

float benchmark_cublas_sgemm(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    cublasHandle_t handle{};
    CUBLAS_CHECK(cublasCreate(&handle));

    // Keep this as an FP32 SGEMM baseline.
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    const float alpha = 1.0f;
    const float beta = 0.0f;

    auto launch = [&]() {
        // cuBLAS uses column-major matrices by default. Our inputs are
        // row-major, so compute C^T = B^T * A^T without copying/transposing.
        //
        // Row-major B[k x n] has the same memory layout as column-major B^T[n x k].
        // Row-major A[m x k] has the same memory layout as column-major A^T[k x m].
        // Column-major C^T[n x m] has the same memory layout as row-major C[m x n].
        CUBLAS_CHECK(cublasSgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            n,          // rows of C^T
            m,          // columns of C^T
            k,
            &alpha,
            d_b,
            n,
            d_a,
            k,
            &beta,
            d_c,
            n));
    };

    for (int i = 0; i < warmup_iterations; ++i) {
        launch();
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start{};
    cudaEvent_t stop{};

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < benchmark_iterations; ++i) {
        launch();
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUBLAS_CHECK(cublasDestroy(handle));

    return elapsed_ms / static_cast<float>(benchmark_iterations);
}
