#include "benchmark_validation.hpp"
#include "matmul.hpp"
#include "cuda_check.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>

namespace {

constexpr int kNaiveBlockX = 16;
constexpr int kNaiveBlockY = 16;

__global__ void matmul_naive_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= m || col >= n) {
        return;
    }

    float sum = 0.0f;

    for (int inner = 0; inner < k; ++inner) {
        sum += a[row * k + inner] * b[inner * n + col];
    }

    c[row * n + col] = sum;
}

template <int Tile>
__global__ void matmul_tiled_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ float tile_a[Tile][Tile];
    __shared__ float tile_b[Tile][Tile];

    const int row = blockIdx.y * Tile + threadIdx.y;
    const int col = blockIdx.x * Tile + threadIdx.x;

    float sum = 0.0f;
    const int num_tiles = (k + Tile - 1) / Tile;

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int a_col = tile * Tile + threadIdx.x;
        const int b_row = tile * Tile + threadIdx.y;

        tile_a[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k)
                ? a[row * k + a_col]
                : 0.0f;

        tile_b[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n)
                ? b[b_row * n + col]
                : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int inner = 0; inner < Tile; ++inner) {
            sum += tile_a[threadIdx.y][inner] *
                   tile_b[inner][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}

template <typename LaunchFn>
float benchmark_kernel(
    LaunchFn launch,
    int warmup_iterations,
    int benchmark_iterations) {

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

    return elapsed_ms / static_cast<float>(benchmark_iterations);
}

template <int Tile>
float benchmark_tiled_impl(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(Tile, Tile);
    const dim3 grid(
        static_cast<unsigned int>((n + Tile - 1) / Tile),
        static_cast<unsigned int>((m + Tile - 1) / Tile));

    return benchmark_kernel(
        [&]() {
            matmul_tiled_kernel<Tile>
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}


// Register-tiled GEMM:
// - 16x16 = 256 threads per block
// - each thread computes a 4x4 patch in registers
// - each block therefore computes a 64x64 output tile
// - K is staged in 16-element chunks
//
// Compared with the one-output-per-thread tiled kernel, this raises
// arithmetic work per shared-memory load and directly targets the MIO
// pressure identified by Nsight Compute.
constexpr int kRegThreadsX = 16;
constexpr int kRegThreadsY = 16;
constexpr int kRegThreadTileM = 4;
constexpr int kRegThreadTileN = 4;
constexpr int kRegBlockM = kRegThreadsY * kRegThreadTileM;  // 64
constexpr int kRegBlockN = kRegThreadsX * kRegThreadTileN;  // 64
constexpr int kRegBlockK = 16;
constexpr int kRegThreads = kRegThreadsX * kRegThreadsY;

__global__ void matmul_register_tiled_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ float tile_a[kRegBlockM][kRegBlockK];
    __shared__ float tile_b[kRegBlockK][kRegBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int linear_tid = ty * kRegThreadsX + tx;

    const int block_row = blockIdx.y * kRegBlockM;
    const int block_col = blockIdx.x * kRegBlockN;

    const int thread_row = ty * kRegThreadTileM;
    const int thread_col = tx * kRegThreadTileN;

    float acc[kRegThreadTileM][kRegThreadTileN] = {};

    for (int k0 = 0; k0 < k; k0 += kRegBlockK) {

        // Cooperative A load: 64 x 16 = 1024 floats.
        #pragma unroll
        for (int index = linear_tid;
             index < kRegBlockM * kRegBlockK;
             index += kRegThreads) {

            const int local_row = index / kRegBlockK;
            const int local_col = index % kRegBlockK;

            const int global_row = block_row + local_row;
            const int global_col = k0 + local_col;

            tile_a[local_row][local_col] =
                (global_row < m && global_col < k)
                    ? a[global_row * k + global_col]
                    : 0.0f;
        }

        // Cooperative B load: 16 x 64 = 1024 floats.
        #pragma unroll
        for (int index = linear_tid;
             index < kRegBlockK * kRegBlockN;
             index += kRegThreads) {

            const int local_row = index / kRegBlockN;
            const int local_col = index % kRegBlockN;

            const int global_row = k0 + local_row;
            const int global_col = block_col + local_col;

            tile_b[local_row][local_col] =
                (global_row < k && global_col < n)
                    ? b[global_row * n + global_col]
                    : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < kRegBlockK; ++kk) {
            float a_reg[kRegThreadTileM];
            float b_reg[kRegThreadTileN];

            #pragma unroll
            for (int i = 0; i < kRegThreadTileM; ++i) {
                a_reg[i] = tile_a[thread_row + i][kk];
            }

            #pragma unroll
            for (int j = 0; j < kRegThreadTileN; ++j) {
                b_reg[j] = tile_b[kk][thread_col + j];
            }

            #pragma unroll
            for (int i = 0; i < kRegThreadTileM; ++i) {
                #pragma unroll
                for (int j = 0; j < kRegThreadTileN; ++j) {
                    acc[i][j] += a_reg[i] * b_reg[j];
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < kRegThreadTileM; ++i) {
        const int row = block_row + thread_row + i;

        #pragma unroll
        for (int j = 0; j < kRegThreadTileN; ++j) {
            const int col = block_col + thread_col + j;

            if (row < m && col < n) {
                c[row * n + col] = acc[i][j];
            }
        }
    }
}



// Warp-coalesced register-tiled GEMM.
//
// Nsight Compute on the previous 4x4/thread kernel showed:
//   * 2-way shared-memory bank conflicts
//   * uncoalesced global stores
//   * heavy MIO-throttle stalls
//
// This layout changes the physical CUDA block from 16x16 to 32x8 so every
// warp has threadIdx.x = 0..31 at a single threadIdx.y.
//
// Each thread computes 8 rows x 2 columns = 16 outputs.
// A 256-thread block still computes a 64x64 output tile.
//
// A is staged TRANSPOSED in shared memory so each warp can fetch its 8 A
// scalars with two aligned float4 shared-memory loads.
// B is consumed as an aligned float2 per thread.
// C is written with contiguous float2 stores across the warp.
constexpr int kWarpThreadsX = 32;
constexpr int kWarpThreadsY = 8;
constexpr int kWarpThreadTileM = 8;
constexpr int kWarpThreadTileN = 2;
constexpr int kWarpBlockM = kWarpThreadsY * kWarpThreadTileM;  // 64
constexpr int kWarpBlockN = kWarpThreadsX * kWarpThreadTileN;  // 64
constexpr int kWarpBlockK = 16;

__global__ void matmul_warp_coalesced_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ __align__(16)
        float tile_a_t[kWarpBlockK][kWarpBlockM];

    __shared__ __align__(16)
        float tile_b[kWarpBlockK][kWarpBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int linear_tid = ty * kWarpThreadsX + tx;

    const int block_row = blockIdx.y * kWarpBlockM;
    const int block_col = blockIdx.x * kWarpBlockN;

    const int thread_row = ty * kWarpThreadTileM;
    const int thread_col = tx * kWarpThreadTileN;

    float acc[kWarpThreadTileM][kWarpThreadTileN] = {};

    for (int k0 = 0; k0 < k; k0 += kWarpBlockK) {

        // One float4 per thread loads the full 64x16 A tile.
        const int a_linear = linear_tid * 4;
        const int a_local_row = a_linear / kWarpBlockK;
        const int a_local_col = a_linear % kWarpBlockK;

        const int a_global_row = block_row + a_local_row;
        const int a_global_col = k0 + a_local_col;

        float4 a_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (a_global_row < m &&
            a_global_col + 3 < k &&
            (k % 4 == 0)) {

            a_vec = *reinterpret_cast<const float4*>(
                &a[a_global_row * k + a_global_col]);

        } else {
            if (a_global_row < m) {
                if (a_global_col + 0 < k) {
                    a_vec.x = a[a_global_row * k + a_global_col + 0];
                }
                if (a_global_col + 1 < k) {
                    a_vec.y = a[a_global_row * k + a_global_col + 1];
                }
                if (a_global_col + 2 < k) {
                    a_vec.z = a[a_global_row * k + a_global_col + 2];
                }
                if (a_global_col + 3 < k) {
                    a_vec.w = a[a_global_row * k + a_global_col + 3];
                }
            }
        }

        // Transpose A while staging it to shared memory.
        tile_a_t[a_local_col + 0][a_local_row] = a_vec.x;
        tile_a_t[a_local_col + 1][a_local_row] = a_vec.y;
        tile_a_t[a_local_col + 2][a_local_row] = a_vec.z;
        tile_a_t[a_local_col + 3][a_local_row] = a_vec.w;

        // One float4 per thread loads the full 16x64 B tile.
        const int b_linear = linear_tid * 4;
        const int b_local_row = b_linear / kWarpBlockN;
        const int b_local_col = b_linear % kWarpBlockN;

        const int b_global_row = k0 + b_local_row;
        const int b_global_col = block_col + b_local_col;

        float4 b_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (b_global_row < k &&
            b_global_col + 3 < n &&
            (n % 4 == 0)) {

            b_vec = *reinterpret_cast<const float4*>(
                &b[b_global_row * n + b_global_col]);

        } else {
            if (b_global_row < k) {
                if (b_global_col + 0 < n) {
                    b_vec.x = b[b_global_row * n + b_global_col + 0];
                }
                if (b_global_col + 1 < n) {
                    b_vec.y = b[b_global_row * n + b_global_col + 1];
                }
                if (b_global_col + 2 < n) {
                    b_vec.z = b[b_global_row * n + b_global_col + 2];
                }
                if (b_global_col + 3 < n) {
                    b_vec.w = b[b_global_row * n + b_global_col + 3];
                }
            }
        }

        *reinterpret_cast<float4*>(
            &tile_b[b_local_row][b_local_col]) = b_vec;

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < kWarpBlockK; ++kk) {

            const float4 a0 =
                *reinterpret_cast<const float4*>(
                    &tile_a_t[kk][thread_row]);

            const float4 a1 =
                *reinterpret_cast<const float4*>(
                    &tile_a_t[kk][thread_row + 4]);

            const float2 b01 =
                *reinterpret_cast<const float2*>(
                    &tile_b[kk][thread_col]);

            const float a_reg[kWarpThreadTileM] = {
                a0.x, a0.y, a0.z, a0.w,
                a1.x, a1.y, a1.z, a1.w
            };

            #pragma unroll
            for (int i = 0; i < kWarpThreadTileM; ++i) {
                acc[i][0] += a_reg[i] * b01.x;
                acc[i][1] += a_reg[i] * b01.y;
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < kWarpThreadTileM; ++i) {
        const int row = block_row + thread_row + i;
        const int col = block_col + thread_col;

        if (row < m) {
            if (col + 1 < n && (n % 2 == 0)) {
                *reinterpret_cast<float2*>(
                    &c[row * n + col]) =
                    make_float2(acc[i][0], acc[i][1]);
            } else {
                if (col < n) {
                    c[row * n + col] = acc[i][0];
                }
                if (col + 1 < n) {
                    c[row * n + col + 1] = acc[i][1];
                }
            }
        }
    }
}



// Milestone 7: XOR-swizzled A staging.
//
// Milestone 6 fixed the old shared-load conflicts and uncoalesced C stores,
// but Nsight Compute found a new 4-way bank conflict while transposing A into
// shared memory.
//
// The logical A tile is still [K][row], but the physical row is permuted:
//
//   physical_row = logical_row XOR ((k / 4) * 8)
//
// Why this shape:
//   * A is loaded from global memory in groups of four K values.
//   * For a warp, those groups are k={0..3}, {4..7}, {8..11}, {12..15}.
//   * The XOR maps those four groups to different 8-row regions.
//   * The 8 consecutive rows needed during compute remain contiguous.
//   * float4 shared-memory loads therefore stay aligned and vectorized.
//
// No padding is required, so shared-memory footprint stays unchanged.
__global__ void matmul_warp_swizzled_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ __align__(16)
        float tile_a_t[kWarpBlockK][kWarpBlockM];

    __shared__ __align__(16)
        float tile_b[kWarpBlockK][kWarpBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int linear_tid = ty * kWarpThreadsX + tx;

    const int block_row = blockIdx.y * kWarpBlockM;
    const int block_col = blockIdx.x * kWarpBlockN;

    const int thread_row = ty * kWarpThreadTileM;
    const int thread_col = tx * kWarpThreadTileN;

    float acc[kWarpThreadTileM][kWarpThreadTileN] = {};

    for (int k0 = 0; k0 < k; k0 += kWarpBlockK) {

        // ---------- A: aligned float4 global load ----------
        const int a_linear = linear_tid * 4;
        const int a_local_row = a_linear / kWarpBlockK;
        const int a_local_col = a_linear % kWarpBlockK;

        const int a_global_row = block_row + a_local_row;
        const int a_global_col = k0 + a_local_col;

        float4 a_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (a_global_row < m &&
            a_global_col + 3 < k &&
            (k % 4 == 0)) {

            a_vec = *reinterpret_cast<const float4*>(
                &a[a_global_row * k + a_global_col]);

        } else {
            if (a_global_row < m) {
                if (a_global_col + 0 < k) {
                    a_vec.x = a[a_global_row * k + a_global_col + 0];
                }
                if (a_global_col + 1 < k) {
                    a_vec.y = a[a_global_row * k + a_global_col + 1];
                }
                if (a_global_col + 2 < k) {
                    a_vec.z = a[a_global_row * k + a_global_col + 2];
                }
                if (a_global_col + 3 < k) {
                    a_vec.w = a[a_global_row * k + a_global_col + 3];
                }
            }
        }

        // XOR-swizzle the transposed A store.
        // a_local_col is always 0, 4, 8, or 12 for aligned full tiles.
        const int a_swizzle =
            (a_local_col >> 2) * kWarpThreadTileM;

        const int a_physical_row =
            a_local_row ^ a_swizzle;

        tile_a_t[a_local_col + 0][a_physical_row] = a_vec.x;
        tile_a_t[a_local_col + 1][a_physical_row] = a_vec.y;
        tile_a_t[a_local_col + 2][a_physical_row] = a_vec.z;
        tile_a_t[a_local_col + 3][a_physical_row] = a_vec.w;

        // ---------- B: aligned float4 global load ----------
        const int b_linear = linear_tid * 4;
        const int b_local_row = b_linear / kWarpBlockN;
        const int b_local_col = b_linear % kWarpBlockN;

        const int b_global_row = k0 + b_local_row;
        const int b_global_col = block_col + b_local_col;

        float4 b_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (b_global_row < k &&
            b_global_col + 3 < n &&
            (n % 4 == 0)) {

            b_vec = *reinterpret_cast<const float4*>(
                &b[b_global_row * n + b_global_col]);

        } else {
            if (b_global_row < k) {
                if (b_global_col + 0 < n) {
                    b_vec.x = b[b_global_row * n + b_global_col + 0];
                }
                if (b_global_col + 1 < n) {
                    b_vec.y = b[b_global_row * n + b_global_col + 1];
                }
                if (b_global_col + 2 < n) {
                    b_vec.z = b[b_global_row * n + b_global_col + 2];
                }
                if (b_global_col + 3 < n) {
                    b_vec.w = b[b_global_row * n + b_global_col + 3];
                }
            }
        }

        *reinterpret_cast<float4*>(
            &tile_b[b_local_row][b_local_col]) = b_vec;

        __syncthreads();

        // ---------- Compute ----------
        #pragma unroll
        for (int kk = 0; kk < kWarpBlockK; ++kk) {

            // Apply the same permutation when reading A.
            // Since thread_row is an 8-row-aligned group and the XOR mask is
            // also a multiple of 8, each logical group remains 8 contiguous
            // floats. That preserves the two aligned float4 loads.
            const int a_read_swizzle =
                (kk >> 2) * kWarpThreadTileM;

            const int a_read_row =
                thread_row ^ a_read_swizzle;

            const float4 a0 =
                *reinterpret_cast<const float4*>(
                    &tile_a_t[kk][a_read_row]);

            const float4 a1 =
                *reinterpret_cast<const float4*>(
                    &tile_a_t[kk][a_read_row + 4]);

            const float2 b01 =
                *reinterpret_cast<const float2*>(
                    &tile_b[kk][thread_col]);

            const float a_reg[kWarpThreadTileM] = {
                a0.x, a0.y, a0.z, a0.w,
                a1.x, a1.y, a1.z, a1.w
            };

            #pragma unroll
            for (int i = 0; i < kWarpThreadTileM; ++i) {
                acc[i][0] += a_reg[i] * b01.x;
                acc[i][1] += a_reg[i] * b01.y;
            }
        }

        __syncthreads();
    }

    // ---------- Coalesced C stores ----------
    #pragma unroll
    for (int i = 0; i < kWarpThreadTileM; ++i) {
        const int row = block_row + thread_row + i;
        const int col = block_col + thread_col;

        if (row < m) {
            if (col + 1 < n && (n % 2 == 0)) {
                *reinterpret_cast<float2*>(
                    &c[row * n + col]) =
                    make_float2(acc[i][0], acc[i][1]);
            } else {
                if (col < n) {
                    c[row * n + col] = acc[i][0];
                }
                if (col + 1 < n) {
                    c[row * n + col + 1] = acc[i][1];
                }
            }
        }
    }
}



// Milestone 8: register-budgeted swizzled GEMM.
//
// Nsight showed that the XOR swizzle removed the shared-memory bank-conflict
// warning, but register usage increased to 65 registers/thread. On the T4,
// that crossed the residency threshold from four 256-thread blocks/SM to
// three blocks/SM.
//
// The launch-bounds contract asks ptxas to compile this kernel for at least
// four 256-thread blocks per SM. The compute loop also avoids the temporary
// a_reg[8] array and consumes float4 components directly.
//
// Goal: preserve the conflict-free memory layout while bringing register use
// back to <= 64 registers/thread and recovering the lost occupancy.
__global__ __launch_bounds__(256, 4)
void matmul_swizzled_regbudget_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ __align__(16)
        float tile_a_t[kWarpBlockK][kWarpBlockM];

    __shared__ __align__(16)
        float tile_b[kWarpBlockK][kWarpBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int linear_tid = ty * kWarpThreadsX + tx;

    const int block_row = blockIdx.y * kWarpBlockM;
    const int block_col = blockIdx.x * kWarpBlockN;

    const int thread_row = ty * kWarpThreadTileM;
    const int thread_col = tx * kWarpThreadTileN;

    // Keep 16 accumulators, but avoid an additional temporary A register array.
    float c00 = 0.0f, c01 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f;
    float c40 = 0.0f, c41 = 0.0f;
    float c50 = 0.0f, c51 = 0.0f;
    float c60 = 0.0f, c61 = 0.0f;
    float c70 = 0.0f, c71 = 0.0f;

    for (int k0 = 0; k0 < k; k0 += kWarpBlockK) {

        // ---------- A: aligned float4 global load ----------
        const int a_linear = linear_tid << 2;
        const int a_local_row = a_linear >> 4;      // / 16
        const int a_local_col = a_linear & 15;      // % 16

        const int a_global_row = block_row + a_local_row;
        const int a_global_col = k0 + a_local_col;

        float4 a_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (a_global_row < m &&
            a_global_col + 3 < k &&
            (k & 3) == 0) {

            a_vec = *reinterpret_cast<const float4*>(
                &a[a_global_row * k + a_global_col]);

        } else if (a_global_row < m) {
            if (a_global_col + 0 < k) a_vec.x = a[a_global_row * k + a_global_col + 0];
            if (a_global_col + 1 < k) a_vec.y = a[a_global_row * k + a_global_col + 1];
            if (a_global_col + 2 < k) a_vec.z = a[a_global_row * k + a_global_col + 2];
            if (a_global_col + 3 < k) a_vec.w = a[a_global_row * k + a_global_col + 3];
        }

        const int a_physical_row =
            a_local_row ^ ((a_local_col >> 2) << 3);

        tile_a_t[a_local_col + 0][a_physical_row] = a_vec.x;
        tile_a_t[a_local_col + 1][a_physical_row] = a_vec.y;
        tile_a_t[a_local_col + 2][a_physical_row] = a_vec.z;
        tile_a_t[a_local_col + 3][a_physical_row] = a_vec.w;

        // ---------- B: aligned float4 global load ----------
        const int b_linear = linear_tid << 2;
        const int b_local_row = b_linear >> 6;      // / 64
        const int b_local_col = b_linear & 63;      // % 64

        const int b_global_row = k0 + b_local_row;
        const int b_global_col = block_col + b_local_col;

        float4 b_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (b_global_row < k &&
            b_global_col + 3 < n &&
            (n & 3) == 0) {

            b_vec = *reinterpret_cast<const float4*>(
                &b[b_global_row * n + b_global_col]);

        } else if (b_global_row < k) {
            if (b_global_col + 0 < n) b_vec.x = b[b_global_row * n + b_global_col + 0];
            if (b_global_col + 1 < n) b_vec.y = b[b_global_row * n + b_global_col + 1];
            if (b_global_col + 2 < n) b_vec.z = b[b_global_row * n + b_global_col + 2];
            if (b_global_col + 3 < n) b_vec.w = b[b_global_row * n + b_global_col + 3];
        }

        *reinterpret_cast<float4*>(
            &tile_b[b_local_row][b_local_col]) = b_vec;

        __syncthreads();

        // ---------- Compute ----------
        #pragma unroll
        for (int kk = 0; kk < kWarpBlockK; ++kk) {

            const int a_read_row =
                thread_row ^ ((kk >> 2) << 3);

            const float4 a0 =
                *reinterpret_cast<const float4*>(
                    &tile_a_t[kk][a_read_row]);

            const float4 a1 =
                *reinterpret_cast<const float4*>(
                    &tile_a_t[kk][a_read_row + 4]);

            const float2 b01 =
                *reinterpret_cast<const float2*>(
                    &tile_b[kk][thread_col]);

            c00 += a0.x * b01.x; c01 += a0.x * b01.y;
            c10 += a0.y * b01.x; c11 += a0.y * b01.y;
            c20 += a0.z * b01.x; c21 += a0.z * b01.y;
            c30 += a0.w * b01.x; c31 += a0.w * b01.y;

            c40 += a1.x * b01.x; c41 += a1.x * b01.y;
            c50 += a1.y * b01.x; c51 += a1.y * b01.y;
            c60 += a1.z * b01.x; c61 += a1.z * b01.y;
            c70 += a1.w * b01.x; c71 += a1.w * b01.y;
        }

        __syncthreads();
    }

    // ---------- Coalesced C stores ----------
    const int col = block_col + thread_col;

    if (col + 1 < n && (n & 1) == 0) {
        if (block_row + thread_row + 0 < m)
            *reinterpret_cast<float2*>(&c[(block_row + thread_row + 0) * n + col]) = make_float2(c00, c01);
        if (block_row + thread_row + 1 < m)
            *reinterpret_cast<float2*>(&c[(block_row + thread_row + 1) * n + col]) = make_float2(c10, c11);
        if (block_row + thread_row + 2 < m)
            *reinterpret_cast<float2*>(&c[(block_row + thread_row + 2) * n + col]) = make_float2(c20, c21);
        if (block_row + thread_row + 3 < m)
            *reinterpret_cast<float2*>(&c[(block_row + thread_row + 3) * n + col]) = make_float2(c30, c31);
        if (block_row + thread_row + 4 < m)
            *reinterpret_cast<float2*>(&c[(block_row + thread_row + 4) * n + col]) = make_float2(c40, c41);
        if (block_row + thread_row + 5 < m)
            *reinterpret_cast<float2*>(&c[(block_row + thread_row + 5) * n + col]) = make_float2(c50, c51);
        if (block_row + thread_row + 6 < m)
            *reinterpret_cast<float2*>(&c[(block_row + thread_row + 6) * n + col]) = make_float2(c60, c61);
        if (block_row + thread_row + 7 < m)
            *reinterpret_cast<float2*>(&c[(block_row + thread_row + 7) * n + col]) = make_float2(c70, c71);
    } else {
        const float out0[8] = {c00, c10, c20, c30, c40, c50, c60, c70};
        const float out1[8] = {c01, c11, c21, c31, c41, c51, c61, c71};

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = block_row + thread_row + i;
            if (row < m) {
                if (col < n) c[row * n + col] = out0[i];
                if (col + 1 < n) c[row * n + col + 1] = out1[i];
            }
        }
    }
}



// Milestone 9: larger 2D register tile.
//
// The best large-matrix Milestone 6 kernel computes 8x2 = 16 outputs/thread.
// Nsight repeatedly showed MIO/shared-memory latency as the remaining dominant
// stall source. This kernel increases math performed per shared-memory load.
//
// Physical block:
//   32 x 8 threads = 256 threads
//
// Thread tile:
//   8 x 4 outputs = 32 accumulators/thread
//
// Block tile:
//   64 x 128 outputs
//
// K tile:
//   8
//
// Per K step each thread consumes:
//   * 2 x float4 from A shared memory
//   * 1 x float4 from B shared memory
// and performs 32 FMAs.
//
// The A tile uses the same conflict-avoiding XOR idea, but with only two
// four-column K groups. B is staged one complete 128-float row per warp.
constexpr int k2DThreadsX = 32;
constexpr int k2DThreadsY = 8;
constexpr int k2DThreadTileM = 8;
constexpr int k2DThreadTileN = 4;
constexpr int k2DBlockM = k2DThreadsY * k2DThreadTileM;  // 64
constexpr int k2DBlockN = k2DThreadsX * k2DThreadTileN;  // 128
constexpr int k2DBlockK = 8;

__global__ __launch_bounds__(256, 3)
void matmul_2d_register_tile_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ __align__(16)
        float tile_a_t[k2DBlockK][k2DBlockM];

    __shared__ __align__(16)
        float tile_b[k2DBlockK][k2DBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * k2DThreadsX + tx;

    const int block_row = blockIdx.y * k2DBlockM;
    const int block_col = blockIdx.x * k2DBlockN;

    const int thread_row = ty * k2DThreadTileM;
    const int thread_col = tx * k2DThreadTileN;

    float acc[k2DThreadTileM][k2DThreadTileN] = {};

    for (int k0 = 0; k0 < k; k0 += k2DBlockK) {

        // ---- Stage A: 64 x 8 = 512 floats ----
        // 128 threads each load one aligned float4.
        if (tid < 128) {
            const int a_linear = tid << 2;
            const int a_local_row = a_linear >> 3;  // / 8
            const int a_local_col = a_linear & 7;   // % 8

            const int a_global_row = block_row + a_local_row;
            const int a_global_col = k0 + a_local_col;

            float4 a_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (a_global_row < m &&
                a_global_col + 3 < k &&
                (k & 3) == 0) {

                a_vec = *reinterpret_cast<const float4*>(
                    &a[a_global_row * k + a_global_col]);

            } else if (a_global_row < m) {
                if (a_global_col + 0 < k)
                    a_vec.x = a[a_global_row * k + a_global_col + 0];
                if (a_global_col + 1 < k)
                    a_vec.y = a[a_global_row * k + a_global_col + 1];
                if (a_global_col + 2 < k)
                    a_vec.z = a[a_global_row * k + a_global_col + 2];
                if (a_global_col + 3 < k)
                    a_vec.w = a[a_global_row * k + a_global_col + 3];
            }

            // local_col is 0 or 4. Toggle the 8-row group for the second
            // K-vector so paired writers land in different banks.
            const int a_physical_row =
                a_local_row ^
                ((a_local_col >> 2) * k2DThreadTileM);

            tile_a_t[a_local_col + 0][a_physical_row] = a_vec.x;
            tile_a_t[a_local_col + 1][a_physical_row] = a_vec.y;
            tile_a_t[a_local_col + 2][a_physical_row] = a_vec.z;
            tile_a_t[a_local_col + 3][a_physical_row] = a_vec.w;
        }

        // ---- Stage B: 8 x 128 = 1024 floats ----
        // Every thread loads one float4. A warp loads one complete B row.
        const int b_local_row = ty;
        const int b_local_col = tx << 2;

        const int b_global_row = k0 + b_local_row;
        const int b_global_col = block_col + b_local_col;

        float4 b_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (b_global_row < k &&
            b_global_col + 3 < n &&
            (n & 3) == 0) {

            b_vec = *reinterpret_cast<const float4*>(
                &b[b_global_row * n + b_global_col]);

        } else if (b_global_row < k) {
            if (b_global_col + 0 < n)
                b_vec.x = b[b_global_row * n + b_global_col + 0];
            if (b_global_col + 1 < n)
                b_vec.y = b[b_global_row * n + b_global_col + 1];
            if (b_global_col + 2 < n)
                b_vec.z = b[b_global_row * n + b_global_col + 2];
            if (b_global_col + 3 < n)
                b_vec.w = b[b_global_row * n + b_global_col + 3];
        }

        *reinterpret_cast<float4*>(
            &tile_b[b_local_row][b_local_col]) = b_vec;

        __syncthreads();

        // ---- Compute ----
        #pragma unroll
        for (int kk = 0; kk < k2DBlockK; ++kk) {

            const int a_read_row =
                thread_row ^
                ((kk >> 2) * k2DThreadTileM);

            const float4 a0 =
                *reinterpret_cast<const float4*>(
                    &tile_a_t[kk][a_read_row]);

            const float4 a1 =
                *reinterpret_cast<const float4*>(
                    &tile_a_t[kk][a_read_row + 4]);

            const float4 b0123 =
                *reinterpret_cast<const float4*>(
                    &tile_b[kk][thread_col]);

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float av =
                    i == 0 ? a0.x :
                    i == 1 ? a0.y :
                    i == 2 ? a0.z : a0.w;

                acc[i][0] += av * b0123.x;
                acc[i][1] += av * b0123.y;
                acc[i][2] += av * b0123.z;
                acc[i][3] += av * b0123.w;
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float av =
                    i == 0 ? a1.x :
                    i == 1 ? a1.y :
                    i == 2 ? a1.z : a1.w;

                acc[i + 4][0] += av * b0123.x;
                acc[i + 4][1] += av * b0123.y;
                acc[i + 4][2] += av * b0123.z;
                acc[i + 4][3] += av * b0123.w;
            }
        }

        __syncthreads();
    }

    // ---- Coalesced output ----
    const int col = block_col + thread_col;

    #pragma unroll
    for (int i = 0; i < k2DThreadTileM; ++i) {
        const int row = block_row + thread_row + i;

        if (row < m) {
            if (col + 3 < n && (n & 3) == 0) {
                *reinterpret_cast<float4*>(
                    &c[row * n + col]) =
                    make_float4(
                        acc[i][0],
                        acc[i][1],
                        acc[i][2],
                        acc[i][3]);
            } else {
                if (col + 0 < n) c[row * n + col + 0] = acc[i][0];
                if (col + 1 < n) c[row * n + col + 1] = acc[i][1];
                if (col + 2 < n) c[row * n + col + 2] = acc[i][2];
                if (col + 3 < n) c[row * n + col + 3] = acc[i][3];
            }
        }
    }
}



// Milestone 10: padded shared-memory A tile.
//
// Milestone 9 reached >3 TFLOP/s at 1024x1024, but Nsight Compute reported
// ~2.7-way bank conflicts while staging A into shared memory.
//
// A common transpose-style fix is padding. Here we use 68 floats instead of
// 64 for the physical A row stride:
//
//     68 floats * 4 bytes = 272 bytes = 17 * 16 bytes
//
// That is important because:
//   * successive K rows shift by 4 banks instead of mapping identically
//   * every K row still begins on a 16-byte boundary
//   * the compute path can therefore keep aligned float4 shared loads
//
// With this padded layout the XOR swizzle is no longer needed, which also
// removes its address-generation instructions from the hot loop.
constexpr int k2DPad = 4;
constexpr int k2DAPhysicalM = k2DBlockM + k2DPad;  // 68

__global__ __launch_bounds__(256, 3)
void matmul_2d_padded_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ __align__(16)
        float tile_a_t[k2DBlockK][k2DAPhysicalM];

    __shared__ __align__(16)
        float tile_b[k2DBlockK][k2DBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * k2DThreadsX + tx;

    const int block_row = blockIdx.y * k2DBlockM;
    const int block_col = blockIdx.x * k2DBlockN;

    const int thread_row = ty * k2DThreadTileM;
    const int thread_col = tx * k2DThreadTileN;

    float acc[k2DThreadTileM][k2DThreadTileN] = {};

    for (int k0 = 0; k0 < k; k0 += k2DBlockK) {

        // ---- Stage A: 64 x 8 = 512 floats ----
        // 128 threads each load one aligned float4.
        if (tid < 128) {
            const int a_linear = tid << 2;
            const int a_local_row = a_linear >> 3;  // / 8
            const int a_local_col = a_linear & 7;   // % 8

            const int a_global_row = block_row + a_local_row;
            const int a_global_col = k0 + a_local_col;

            float4 a_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (a_global_row < m &&
                a_global_col + 3 < k &&
                (k & 3) == 0) {

                a_vec = *reinterpret_cast<const float4*>(
                    &a[a_global_row * k + a_global_col]);

            } else if (a_global_row < m) {
                if (a_global_col + 0 < k)
                    a_vec.x = a[a_global_row * k + a_global_col + 0];
                if (a_global_col + 1 < k)
                    a_vec.y = a[a_global_row * k + a_global_col + 1];
                if (a_global_col + 2 < k)
                    a_vec.z = a[a_global_row * k + a_global_col + 2];
                if (a_global_col + 3 < k)
                    a_vec.w = a[a_global_row * k + a_global_col + 3];
            }

            // Padded transposed store. No XOR required.
            tile_a_t[a_local_col + 0][a_local_row] = a_vec.x;
            tile_a_t[a_local_col + 1][a_local_row] = a_vec.y;
            tile_a_t[a_local_col + 2][a_local_row] = a_vec.z;
            tile_a_t[a_local_col + 3][a_local_row] = a_vec.w;
        }

        // ---- Stage B: 8 x 128 = 1024 floats ----
        // Every thread loads one float4. One warp loads one full B row.
        const int b_local_row = ty;
        const int b_local_col = tx << 2;

        const int b_global_row = k0 + b_local_row;
        const int b_global_col = block_col + b_local_col;

        float4 b_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (b_global_row < k &&
            b_global_col + 3 < n &&
            (n & 3) == 0) {

            b_vec = *reinterpret_cast<const float4*>(
                &b[b_global_row * n + b_global_col]);

        } else if (b_global_row < k) {
            if (b_global_col + 0 < n)
                b_vec.x = b[b_global_row * n + b_global_col + 0];
            if (b_global_col + 1 < n)
                b_vec.y = b[b_global_row * n + b_global_col + 1];
            if (b_global_col + 2 < n)
                b_vec.z = b[b_global_row * n + b_global_col + 2];
            if (b_global_col + 3 < n)
                b_vec.w = b[b_global_row * n + b_global_col + 3];
        }

        *reinterpret_cast<float4*>(
            &tile_b[b_local_row][b_local_col]) = b_vec;

        __syncthreads();

        // ---- Compute ----
        #pragma unroll
        for (int kk = 0; kk < k2DBlockK; ++kk) {

            const float4 a0 =
                *reinterpret_cast<const float4*>(
                    &tile_a_t[kk][thread_row]);

            const float4 a1 =
                *reinterpret_cast<const float4*>(
                    &tile_a_t[kk][thread_row + 4]);

            const float4 b0123 =
                *reinterpret_cast<const float4*>(
                    &tile_b[kk][thread_col]);

            acc[0][0] += a0.x * b0123.x;
            acc[0][1] += a0.x * b0123.y;
            acc[0][2] += a0.x * b0123.z;
            acc[0][3] += a0.x * b0123.w;

            acc[1][0] += a0.y * b0123.x;
            acc[1][1] += a0.y * b0123.y;
            acc[1][2] += a0.y * b0123.z;
            acc[1][3] += a0.y * b0123.w;

            acc[2][0] += a0.z * b0123.x;
            acc[2][1] += a0.z * b0123.y;
            acc[2][2] += a0.z * b0123.z;
            acc[2][3] += a0.z * b0123.w;

            acc[3][0] += a0.w * b0123.x;
            acc[3][1] += a0.w * b0123.y;
            acc[3][2] += a0.w * b0123.z;
            acc[3][3] += a0.w * b0123.w;

            acc[4][0] += a1.x * b0123.x;
            acc[4][1] += a1.x * b0123.y;
            acc[4][2] += a1.x * b0123.z;
            acc[4][3] += a1.x * b0123.w;

            acc[5][0] += a1.y * b0123.x;
            acc[5][1] += a1.y * b0123.y;
            acc[5][2] += a1.y * b0123.z;
            acc[5][3] += a1.y * b0123.w;

            acc[6][0] += a1.z * b0123.x;
            acc[6][1] += a1.z * b0123.y;
            acc[6][2] += a1.z * b0123.z;
            acc[6][3] += a1.z * b0123.w;

            acc[7][0] += a1.w * b0123.x;
            acc[7][1] += a1.w * b0123.y;
            acc[7][2] += a1.w * b0123.z;
            acc[7][3] += a1.w * b0123.w;
        }

        __syncthreads();
    }

    // ---- Coalesced float4 output ----
    const int col = block_col + thread_col;

    #pragma unroll
    for (int i = 0; i < k2DThreadTileM; ++i) {
        const int row = block_row + thread_row + i;

        if (row < m) {
            if (col + 3 < n && (n & 3) == 0) {
                *reinterpret_cast<float4*>(
                    &c[row * n + col]) =
                    make_float4(
                        acc[i][0],
                        acc[i][1],
                        acc[i][2],
                        acc[i][3]);
            } else {
                if (col + 0 < n) c[row * n + col + 0] = acc[i][0];
                if (col + 1 < n) c[row * n + col + 1] = acc[i][1];
                if (col + 2 < n) c[row * n + col + 2] = acc[i][2];
                if (col + 3 < n) c[row * n + col + 3] = acc[i][3];
            }
        }
    }
}



// Milestone 11: register-budgeted padded 64x128 GEMM.
//
// Milestone 10 removed the shared-memory conflict, but Nsight reported
// 73 registers/thread. With 256 threads/block that limits the T4 to three
// resident blocks/SM (120 blocks total across 40 SMs).
//
// The 1024x1024 grid contains 128 blocks, so only eight blocks spill into a
// second execution wave. If we reach <=64 registers/thread, four blocks/SM
// become possible and all 128 blocks can fit inside a single 160-block wave.
//
// This variant therefore:
//   * keeps the conflict-free 68-float padded A stride
//   * keeps the 64x128 output tile and 8x4 thread tile
//   * requests four 256-thread blocks/SM with launch_bounds
//   * shortens temporary live ranges in the compute loop
//   * loads the second A float4 only after the first four rows are accumulated
__global__ __launch_bounds__(256, 4)
void matmul_2d_padded_regbudget_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ __align__(16)
        float tile_a_t[k2DBlockK][k2DAPhysicalM];

    __shared__ __align__(16)
        float tile_b[k2DBlockK][k2DBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * k2DThreadsX + tx;

    const int block_row = blockIdx.y * k2DBlockM;
    const int block_col = blockIdx.x * k2DBlockN;

    const int thread_row = ty * k2DThreadTileM;
    const int thread_col = tx * k2DThreadTileN;

    float acc[k2DThreadTileM][k2DThreadTileN] = {};

    for (int k0 = 0; k0 < k; k0 += k2DBlockK) {

        // ---- Stage A ----
        if (tid < 128) {
            const int a_linear = tid << 2;
            const int a_local_row = a_linear >> 3;
            const int a_local_col = a_linear & 7;

            const int a_global_row = block_row + a_local_row;
            const int a_global_col = k0 + a_local_col;

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (a_global_row < m &&
                a_global_col + 3 < k &&
                (k & 3) == 0) {

                v = *reinterpret_cast<const float4*>(
                    &a[a_global_row * k + a_global_col]);

            } else if (a_global_row < m) {
                if (a_global_col + 0 < k)
                    v.x = a[a_global_row * k + a_global_col + 0];
                if (a_global_col + 1 < k)
                    v.y = a[a_global_row * k + a_global_col + 1];
                if (a_global_col + 2 < k)
                    v.z = a[a_global_row * k + a_global_col + 2];
                if (a_global_col + 3 < k)
                    v.w = a[a_global_row * k + a_global_col + 3];
            }

            tile_a_t[a_local_col + 0][a_local_row] = v.x;
            tile_a_t[a_local_col + 1][a_local_row] = v.y;
            tile_a_t[a_local_col + 2][a_local_row] = v.z;
            tile_a_t[a_local_col + 3][a_local_row] = v.w;
        }

        // ---- Stage B ----
        const int b_local_row = ty;
        const int b_local_col = tx << 2;
        const int b_global_row = k0 + b_local_row;
        const int b_global_col = block_col + b_local_col;

        float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (b_global_row < k &&
            b_global_col + 3 < n &&
            (n & 3) == 0) {

            bv = *reinterpret_cast<const float4*>(
                &b[b_global_row * n + b_global_col]);

        } else if (b_global_row < k) {
            if (b_global_col + 0 < n)
                bv.x = b[b_global_row * n + b_global_col + 0];
            if (b_global_col + 1 < n)
                bv.y = b[b_global_row * n + b_global_col + 1];
            if (b_global_col + 2 < n)
                bv.z = b[b_global_row * n + b_global_col + 2];
            if (b_global_col + 3 < n)
                bv.w = b[b_global_row * n + b_global_col + 3];
        }

        *reinterpret_cast<float4*>(
            &tile_b[b_local_row][b_local_col]) = bv;

        __syncthreads();

        // ---- Compute with shortened temporary live ranges ----
        #pragma unroll
        for (int kk = 0; kk < k2DBlockK; ++kk) {

            const float4 b4 =
                *reinterpret_cast<const float4*>(
                    &tile_b[kk][thread_col]);

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][thread_row]);

                acc[0][0] += a4.x * b4.x;
                acc[0][1] += a4.x * b4.y;
                acc[0][2] += a4.x * b4.z;
                acc[0][3] += a4.x * b4.w;

                acc[1][0] += a4.y * b4.x;
                acc[1][1] += a4.y * b4.y;
                acc[1][2] += a4.y * b4.z;
                acc[1][3] += a4.y * b4.w;

                acc[2][0] += a4.z * b4.x;
                acc[2][1] += a4.z * b4.y;
                acc[2][2] += a4.z * b4.z;
                acc[2][3] += a4.z * b4.w;

                acc[3][0] += a4.w * b4.x;
                acc[3][1] += a4.w * b4.y;
                acc[3][2] += a4.w * b4.z;
                acc[3][3] += a4.w * b4.w;
            }

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][thread_row + 4]);

                acc[4][0] += a4.x * b4.x;
                acc[4][1] += a4.x * b4.y;
                acc[4][2] += a4.x * b4.z;
                acc[4][3] += a4.x * b4.w;

                acc[5][0] += a4.y * b4.x;
                acc[5][1] += a4.y * b4.y;
                acc[5][2] += a4.y * b4.z;
                acc[5][3] += a4.y * b4.w;

                acc[6][0] += a4.z * b4.x;
                acc[6][1] += a4.z * b4.y;
                acc[6][2] += a4.z * b4.z;
                acc[6][3] += a4.z * b4.w;

                acc[7][0] += a4.w * b4.x;
                acc[7][1] += a4.w * b4.y;
                acc[7][2] += a4.w * b4.z;
                acc[7][3] += a4.w * b4.w;
            }
        }

        __syncthreads();
    }

    // ---- Coalesced output ----
    const int col = block_col + thread_col;

    #pragma unroll
    for (int i = 0; i < k2DThreadTileM; ++i) {
        const int row = block_row + thread_row + i;

        if (row < m) {
            if (col + 3 < n && (n & 3) == 0) {
                *reinterpret_cast<float4*>(
                    &c[row * n + col]) =
                    make_float4(
                        acc[i][0],
                        acc[i][1],
                        acc[i][2],
                        acc[i][3]);
            } else {
                if (col + 0 < n) c[row * n + col + 0] = acc[i][0];
                if (col + 1 < n) c[row * n + col + 1] = acc[i][1];
                if (col + 2 < n) c[row * n + col + 2] = acc[i][2];
                if (col + 3 < n) c[row * n + col + 3] = acc[i][3];
            }
        }
    }
}



// Milestone 12: grid-balanced padded GEMM.
//
// Milestone 11 reached exactly 64 registers/thread and allowed four
// 256-thread blocks/SM. For a 1024x1024 matrix the 64x128 tile launches only
// 128 blocks, while 40 T4 SMs can now hold up to 160 such blocks. Nsight
// therefore reported only 0.8 full waves.
//
// This variant trades a small amount of A reuse for better grid geometry:
//
//   block:       32 x 7 threads = 224 threads = 7 full warps
//   thread tile: 8 x 4 outputs
//   block tile:  56 x 128 outputs
//   K tile:      8
//   A stride:    60 floats (56 + 4 padding)
//
// At 1024x1024 this creates:
//
//   ceil(1024 / 128) * ceil(1024 / 56)
//   = 8 * 19
//   = 152 blocks
//
// With four resident blocks/SM the device capacity is 160 blocks, so the
// launch should fill ~95% of a single wave instead of ~80%.
constexpr int kGBThreadsX = 32;
constexpr int kGBThreadsY = 7;
constexpr int kGBThreadTileM = 8;
constexpr int kGBThreadTileN = 4;
constexpr int kGBBlockM = kGBThreadsY * kGBThreadTileM;  // 56
constexpr int kGBBlockN = kGBThreadsX * kGBThreadTileN;  // 128
constexpr int kGBBlockK = 8;
constexpr int kGBAPhysicalM = kGBBlockM + 4;              // 60

__global__ __launch_bounds__(224, 4)
void matmul_grid_balanced_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ __align__(16)
        float tile_a_t[kGBBlockK][kGBAPhysicalM];

    __shared__ __align__(16)
        float tile_b[kGBBlockK][kGBBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kGBThreadsX + tx;

    const int block_row = blockIdx.y * kGBBlockM;
    const int block_col = blockIdx.x * kGBBlockN;

    const int thread_row = ty * kGBThreadTileM;
    const int thread_col = tx * kGBThreadTileN;

    float acc[kGBThreadTileM][kGBThreadTileN] = {};

    for (int k0 = 0; k0 < k; k0 += kGBBlockK) {

        // ---- Stage A: 56 x 8 = 448 floats = 112 float4 loads ----
        if (tid < 112) {
            const int a_linear = tid << 2;
            const int a_local_row = a_linear >> 3;
            const int a_local_col = a_linear & 7;

            const int a_global_row = block_row + a_local_row;
            const int a_global_col = k0 + a_local_col;

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (a_global_row < m &&
                a_global_col + 3 < k &&
                (k & 3) == 0) {

                v = *reinterpret_cast<const float4*>(
                    &a[a_global_row * k + a_global_col]);

            } else if (a_global_row < m) {
                if (a_global_col + 0 < k)
                    v.x = a[a_global_row * k + a_global_col + 0];
                if (a_global_col + 1 < k)
                    v.y = a[a_global_row * k + a_global_col + 1];
                if (a_global_col + 2 < k)
                    v.z = a[a_global_row * k + a_global_col + 2];
                if (a_global_col + 3 < k)
                    v.w = a[a_global_row * k + a_global_col + 3];
            }

            tile_a_t[a_local_col + 0][a_local_row] = v.x;
            tile_a_t[a_local_col + 1][a_local_row] = v.y;
            tile_a_t[a_local_col + 2][a_local_row] = v.z;
            tile_a_t[a_local_col + 3][a_local_row] = v.w;
        }

        // ---- Stage B: 8 x 128 = 1024 floats = 256 float4 loads ----
        //
        // Seven full warps load rows 0..6. Warp 0 then loads row 7.
        const int b_first_index = tid;

        if (b_first_index < 224) {
            const int b_local_row = b_first_index >> 5;  // / 32
            const int b_vec_col = b_first_index & 31;
            const int b_local_col = b_vec_col << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (b_global_row < k &&
                b_global_col + 3 < n &&
                (n & 3) == 0) {

                bv = *reinterpret_cast<const float4*>(
                    &b[b_global_row * n + b_global_col]);

            } else if (b_global_row < k) {
                if (b_global_col + 0 < n)
                    bv.x = b[b_global_row * n + b_global_col + 0];
                if (b_global_col + 1 < n)
                    bv.y = b[b_global_row * n + b_global_col + 1];
                if (b_global_col + 2 < n)
                    bv.z = b[b_global_row * n + b_global_col + 2];
                if (b_global_col + 3 < n)
                    bv.w = b[b_global_row * n + b_global_col + 3];
            }

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        if (tid < 32) {
            const int b_local_row = 7;
            const int b_local_col = tid << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (b_global_row < k &&
                b_global_col + 3 < n &&
                (n & 3) == 0) {

                bv = *reinterpret_cast<const float4*>(
                    &b[b_global_row * n + b_global_col]);

            } else if (b_global_row < k) {
                if (b_global_col + 0 < n)
                    bv.x = b[b_global_row * n + b_global_col + 0];
                if (b_global_col + 1 < n)
                    bv.y = b[b_global_row * n + b_global_col + 1];
                if (b_global_col + 2 < n)
                    bv.z = b[b_global_row * n + b_global_col + 2];
                if (b_global_col + 3 < n)
                    bv.w = b[b_global_row * n + b_global_col + 3];
            }

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        __syncthreads();

        // ---- Compute ----
        #pragma unroll
        for (int kk = 0; kk < kGBBlockK; ++kk) {

            const float4 b4 =
                *reinterpret_cast<const float4*>(
                    &tile_b[kk][thread_col]);

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][thread_row]);

                acc[0][0] += a4.x * b4.x;
                acc[0][1] += a4.x * b4.y;
                acc[0][2] += a4.x * b4.z;
                acc[0][3] += a4.x * b4.w;

                acc[1][0] += a4.y * b4.x;
                acc[1][1] += a4.y * b4.y;
                acc[1][2] += a4.y * b4.z;
                acc[1][3] += a4.y * b4.w;

                acc[2][0] += a4.z * b4.x;
                acc[2][1] += a4.z * b4.y;
                acc[2][2] += a4.z * b4.z;
                acc[2][3] += a4.z * b4.w;

                acc[3][0] += a4.w * b4.x;
                acc[3][1] += a4.w * b4.y;
                acc[3][2] += a4.w * b4.z;
                acc[3][3] += a4.w * b4.w;
            }

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][thread_row + 4]);

                acc[4][0] += a4.x * b4.x;
                acc[4][1] += a4.x * b4.y;
                acc[4][2] += a4.x * b4.z;
                acc[4][3] += a4.x * b4.w;

                acc[5][0] += a4.y * b4.x;
                acc[5][1] += a4.y * b4.y;
                acc[5][2] += a4.y * b4.z;
                acc[5][3] += a4.y * b4.w;

                acc[6][0] += a4.z * b4.x;
                acc[6][1] += a4.z * b4.y;
                acc[6][2] += a4.z * b4.z;
                acc[6][3] += a4.z * b4.w;

                acc[7][0] += a4.w * b4.x;
                acc[7][1] += a4.w * b4.y;
                acc[7][2] += a4.w * b4.z;
                acc[7][3] += a4.w * b4.w;
            }
        }

        __syncthreads();
    }

    // ---- Coalesced output ----
    const int col = block_col + thread_col;

    #pragma unroll
    for (int i = 0; i < kGBThreadTileM; ++i) {
        const int row = block_row + thread_row + i;

        if (row < m) {
            if (col + 3 < n && (n & 3) == 0) {
                *reinterpret_cast<float4*>(
                    &c[row * n + col]) =
                    make_float4(
                        acc[i][0],
                        acc[i][1],
                        acc[i][2],
                        acc[i][3]);
            } else {
                if (col + 0 < n) c[row * n + col + 0] = acc[i][0];
                if (col + 1 < n) c[row * n + col + 1] = acc[i][1];
                if (col + 2 < n) c[row * n + col + 2] = acc[i][2];
                if (col + 3 < n) c[row * n + col + 3] = acc[i][3];
            }
        }
    }
}



// Milestone 13: grid-balanced K=16 staging.
//
// Milestone 12 fixed grid underfill, but its K=8 staging still performs two
// block-wide barriers every eight K values. It also loads the 56x8 A tile
// with only 112 float4 operations, which leaves half of one warp behind a
// conditional.
//
// K=16 has a useful mapping for the existing 224-thread block:
//
//   A tile: 56 x 16 = 896 floats = 224 float4 values
//           -> exactly one float4 per thread
//
//   B tile: 16 x 128 = 2048 floats = 512 float4 values
//           -> two complete 224-thread passes + two complete warps
//
// The deeper K tile halves the number of outer-loop barriers.
//
// A uses a 64-row physical shared-memory layout plus an XOR row permutation.
// For the four float4 K groups (0,4,8,12), XOR offsets 0,8,16,24 spread
// cooperative stores across shared-memory banks while keeping each 8-row
// compute group contiguous for aligned float4 loads.
constexpr int kGBK16BlockK = 16;
constexpr int kGBK16APhysicalM = 64;

__global__ __launch_bounds__(224, 4)
void matmul_grid_balanced_k16_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ __align__(16)
        float tile_a_t[kGBK16BlockK][kGBK16APhysicalM];

    __shared__ __align__(16)
        float tile_b[kGBK16BlockK][kGBBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kGBThreadsX + tx;

    const int block_row = blockIdx.y * kGBBlockM;
    const int block_col = blockIdx.x * kGBBlockN;

    const int thread_row = ty * kGBThreadTileM;
    const int thread_col = tx * kGBThreadTileN;

    float acc[kGBThreadTileM][kGBThreadTileN] = {};

    for (int k0 = 0; k0 < k; k0 += kGBK16BlockK) {

        // ---- Stage A: exactly one float4 per thread ----
        //
        // 224 threads * 4 floats = 896 floats = 56 x 16.
        const int a_linear = tid << 2;
        const int a_local_row = a_linear >> 4;   // / 16
        const int a_local_col = a_linear & 15;   // 0,4,8,12

        const int a_global_row = block_row + a_local_row;
        const int a_global_col = k0 + a_local_col;

        float4 av = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (a_global_row < m &&
            a_global_col + 3 < k &&
            (k & 3) == 0) {

            av = *reinterpret_cast<const float4*>(
                &a[a_global_row * k + a_global_col]);

        } else if (a_global_row < m) {
            if (a_global_col + 0 < k)
                av.x = a[a_global_row * k + a_global_col + 0];
            if (a_global_col + 1 < k)
                av.y = a[a_global_row * k + a_global_col + 1];
            if (a_global_col + 2 < k)
                av.z = a[a_global_row * k + a_global_col + 2];
            if (a_global_col + 3 < k)
                av.w = a[a_global_row * k + a_global_col + 3];
        }

        const int a_group = a_local_col >> 2;
        const int a_physical_row =
            a_local_row ^ (a_group * kGBThreadTileM);

        tile_a_t[a_local_col + 0][a_physical_row] = av.x;
        tile_a_t[a_local_col + 1][a_physical_row] = av.y;
        tile_a_t[a_local_col + 2][a_physical_row] = av.z;
        tile_a_t[a_local_col + 3][a_physical_row] = av.w;

        // ---- Stage B: 512 float4 values ----
        //
        // Passes 0 and 1 are complete for all seven warps:
        //   pass 0 -> rows 0..6
        //   pass 1 -> rows 7..13
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int vec_index = tid + pass * 224;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (b_global_row < k &&
                b_global_col + 3 < n &&
                (n & 3) == 0) {

                bv = *reinterpret_cast<const float4*>(
                    &b[b_global_row * n + b_global_col]);

            } else if (b_global_row < k) {
                if (b_global_col + 0 < n)
                    bv.x = b[b_global_row * n + b_global_col + 0];
                if (b_global_col + 1 < n)
                    bv.y = b[b_global_row * n + b_global_col + 1];
                if (b_global_col + 2 < n)
                    bv.z = b[b_global_row * n + b_global_col + 2];
                if (b_global_col + 3 < n)
                    bv.w = b[b_global_row * n + b_global_col + 3];
            }

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        // Rows 14 and 15 are loaded by two complete warps.
        if (tid < 64) {
            const int vec_index = 448 + tid;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (b_global_row < k &&
                b_global_col + 3 < n &&
                (n & 3) == 0) {

                bv = *reinterpret_cast<const float4*>(
                    &b[b_global_row * n + b_global_col]);

            } else if (b_global_row < k) {
                if (b_global_col + 0 < n)
                    bv.x = b[b_global_row * n + b_global_col + 0];
                if (b_global_col + 1 < n)
                    bv.y = b[b_global_row * n + b_global_col + 1];
                if (b_global_col + 2 < n)
                    bv.z = b[b_global_row * n + b_global_col + 2];
                if (b_global_col + 3 < n)
                    bv.w = b[b_global_row * n + b_global_col + 3];
            }

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        __syncthreads();

        // ---- Compute 16 K values ----
        #pragma unroll
        for (int kk = 0; kk < kGBK16BlockK; ++kk) {

            const float4 b4 =
                *reinterpret_cast<const float4*>(
                    &tile_b[kk][thread_col]);

            const int a_read_row =
                thread_row ^
                ((kk >> 2) * kGBThreadTileM);

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row]);

                acc[0][0] += a4.x * b4.x;
                acc[0][1] += a4.x * b4.y;
                acc[0][2] += a4.x * b4.z;
                acc[0][3] += a4.x * b4.w;

                acc[1][0] += a4.y * b4.x;
                acc[1][1] += a4.y * b4.y;
                acc[1][2] += a4.y * b4.z;
                acc[1][3] += a4.y * b4.w;

                acc[2][0] += a4.z * b4.x;
                acc[2][1] += a4.z * b4.y;
                acc[2][2] += a4.z * b4.z;
                acc[2][3] += a4.z * b4.w;

                acc[3][0] += a4.w * b4.x;
                acc[3][1] += a4.w * b4.y;
                acc[3][2] += a4.w * b4.z;
                acc[3][3] += a4.w * b4.w;
            }

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row + 4]);

                acc[4][0] += a4.x * b4.x;
                acc[4][1] += a4.x * b4.y;
                acc[4][2] += a4.x * b4.z;
                acc[4][3] += a4.x * b4.w;

                acc[5][0] += a4.y * b4.x;
                acc[5][1] += a4.y * b4.y;
                acc[5][2] += a4.y * b4.z;
                acc[5][3] += a4.y * b4.w;

                acc[6][0] += a4.z * b4.x;
                acc[6][1] += a4.z * b4.y;
                acc[6][2] += a4.z * b4.z;
                acc[6][3] += a4.z * b4.w;

                acc[7][0] += a4.w * b4.x;
                acc[7][1] += a4.w * b4.y;
                acc[7][2] += a4.w * b4.z;
                acc[7][3] += a4.w * b4.w;
            }
        }

        __syncthreads();
    }

    // ---- Coalesced float4 output ----
    const int col = block_col + thread_col;

    #pragma unroll
    for (int i = 0; i < kGBThreadTileM; ++i) {
        const int row = block_row + thread_row + i;

        if (row < m) {
            if (col + 3 < n && (n & 3) == 0) {
                *reinterpret_cast<float4*>(
                    &c[row * n + col]) =
                    make_float4(
                        acc[i][0],
                        acc[i][1],
                        acc[i][2],
                        acc[i][3]);
            } else {
                if (col + 0 < n) c[row * n + col + 0] = acc[i][0];
                if (col + 1 < n) c[row * n + col + 1] = acc[i][1];
                if (col + 2 < n) c[row * n + col + 2] = acc[i][2];
                if (col + 3 < n) c[row * n + col + 3] = acc[i][3];
            }
        }
    }
}



// Milestone 14: scalarized K=16 accumulators.
//
// Milestone 13's ptxas report showed:
//
//   16-byte stack frame
//   12-byte spill stores
//   20-byte spill loads
//   72 registers/thread
//
// Nsight also reported inefficient local loads/stores. The only persistent
// per-thread aggregate in the compute path was:
//
//   float acc[8][4]
//
// This variant preserves the exact Milestone 13 launch geometry and K=16
// staging, but replaces the 8x4 accumulator array with 32 named scalar
// accumulators. Output stores are also written explicitly so the compiler
// never needs variable-indexed accumulator addressing.
//
// Goal:
//   * keep <=73 registers/thread
//   * eliminate stack frame and spills
//   * eliminate Nsight local-memory warnings
//   * preserve the 152-block / 0.95-wave launch geometry
__global__ __launch_bounds__(224, 4)
void matmul_grid_balanced_k16_scalar_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ __align__(16)
        float tile_a_t[kGBK16BlockK][kGBK16APhysicalM];

    __shared__ __align__(16)
        float tile_b[kGBK16BlockK][kGBBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kGBThreadsX + tx;

    const int block_row = blockIdx.y * kGBBlockM;
    const int block_col = blockIdx.x * kGBBlockN;

    const int thread_row = ty * kGBThreadTileM;
    const int thread_col = tx * kGBThreadTileN;

    // 8 rows x 4 columns = 32 scalar accumulators.
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;
    float c40 = 0.0f, c41 = 0.0f, c42 = 0.0f, c43 = 0.0f;
    float c50 = 0.0f, c51 = 0.0f, c52 = 0.0f, c53 = 0.0f;
    float c60 = 0.0f, c61 = 0.0f, c62 = 0.0f, c63 = 0.0f;
    float c70 = 0.0f, c71 = 0.0f, c72 = 0.0f, c73 = 0.0f;

    for (int k0 = 0; k0 < k; k0 += kGBK16BlockK) {

        // ---- Stage A: exactly one float4 per thread ----
        const int a_linear = tid << 2;
        const int a_local_row = a_linear >> 4;
        const int a_local_col = a_linear & 15;

        const int a_global_row = block_row + a_local_row;
        const int a_global_col = k0 + a_local_col;

        float4 av = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (a_global_row < m &&
            a_global_col + 3 < k &&
            (k & 3) == 0) {

            av = *reinterpret_cast<const float4*>(
                &a[a_global_row * k + a_global_col]);

        } else if (a_global_row < m) {
            if (a_global_col + 0 < k)
                av.x = a[a_global_row * k + a_global_col + 0];
            if (a_global_col + 1 < k)
                av.y = a[a_global_row * k + a_global_col + 1];
            if (a_global_col + 2 < k)
                av.z = a[a_global_row * k + a_global_col + 2];
            if (a_global_col + 3 < k)
                av.w = a[a_global_row * k + a_global_col + 3];
        }

        const int a_group = a_local_col >> 2;
        const int a_physical_row =
            a_local_row ^ (a_group * kGBThreadTileM);

        tile_a_t[a_local_col + 0][a_physical_row] = av.x;
        tile_a_t[a_local_col + 1][a_physical_row] = av.y;
        tile_a_t[a_local_col + 2][a_physical_row] = av.z;
        tile_a_t[a_local_col + 3][a_physical_row] = av.w;

        // ---- Stage B: two full-block passes ----
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int vec_index = tid + pass * 224;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (b_global_row < k &&
                b_global_col + 3 < n &&
                (n & 3) == 0) {

                bv = *reinterpret_cast<const float4*>(
                    &b[b_global_row * n + b_global_col]);

            } else if (b_global_row < k) {
                if (b_global_col + 0 < n)
                    bv.x = b[b_global_row * n + b_global_col + 0];
                if (b_global_col + 1 < n)
                    bv.y = b[b_global_row * n + b_global_col + 1];
                if (b_global_col + 2 < n)
                    bv.z = b[b_global_row * n + b_global_col + 2];
                if (b_global_col + 3 < n)
                    bv.w = b[b_global_row * n + b_global_col + 3];
            }

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        // Rows 14 and 15: exactly two complete warps.
        if (tid < 64) {
            const int vec_index = 448 + tid;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (b_global_row < k &&
                b_global_col + 3 < n &&
                (n & 3) == 0) {

                bv = *reinterpret_cast<const float4*>(
                    &b[b_global_row * n + b_global_col]);

            } else if (b_global_row < k) {
                if (b_global_col + 0 < n)
                    bv.x = b[b_global_row * n + b_global_col + 0];
                if (b_global_col + 1 < n)
                    bv.y = b[b_global_row * n + b_global_col + 1];
                if (b_global_col + 2 < n)
                    bv.z = b[b_global_row * n + b_global_col + 2];
                if (b_global_col + 3 < n)
                    bv.w = b[b_global_row * n + b_global_col + 3];
            }

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        __syncthreads();

        // ---- Compute ----
        #pragma unroll
        for (int kk = 0; kk < kGBK16BlockK; ++kk) {

            const float4 b4 =
                *reinterpret_cast<const float4*>(
                    &tile_b[kk][thread_col]);

            const int a_read_row =
                thread_row ^
                ((kk >> 2) * kGBThreadTileM);

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row]);

                c00 += a4.x * b4.x; c01 += a4.x * b4.y;
                c02 += a4.x * b4.z; c03 += a4.x * b4.w;

                c10 += a4.y * b4.x; c11 += a4.y * b4.y;
                c12 += a4.y * b4.z; c13 += a4.y * b4.w;

                c20 += a4.z * b4.x; c21 += a4.z * b4.y;
                c22 += a4.z * b4.z; c23 += a4.z * b4.w;

                c30 += a4.w * b4.x; c31 += a4.w * b4.y;
                c32 += a4.w * b4.z; c33 += a4.w * b4.w;
            }

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row + 4]);

                c40 += a4.x * b4.x; c41 += a4.x * b4.y;
                c42 += a4.x * b4.z; c43 += a4.x * b4.w;

                c50 += a4.y * b4.x; c51 += a4.y * b4.y;
                c52 += a4.y * b4.z; c53 += a4.y * b4.w;

                c60 += a4.z * b4.x; c61 += a4.z * b4.y;
                c62 += a4.z * b4.z; c63 += a4.z * b4.w;

                c70 += a4.w * b4.x; c71 += a4.w * b4.y;
                c72 += a4.w * b4.z; c73 += a4.w * b4.w;
            }
        }

        __syncthreads();
    }

    // ---- Explicit coalesced output ----
    const int col = block_col + thread_col;

    if (col + 3 < n && (n & 3) == 0) {
        if (block_row + thread_row + 0 < m)
            *reinterpret_cast<float4*>(
                &c[(block_row + thread_row + 0) * n + col]) =
                make_float4(c00, c01, c02, c03);

        if (block_row + thread_row + 1 < m)
            *reinterpret_cast<float4*>(
                &c[(block_row + thread_row + 1) * n + col]) =
                make_float4(c10, c11, c12, c13);

        if (block_row + thread_row + 2 < m)
            *reinterpret_cast<float4*>(
                &c[(block_row + thread_row + 2) * n + col]) =
                make_float4(c20, c21, c22, c23);

        if (block_row + thread_row + 3 < m)
            *reinterpret_cast<float4*>(
                &c[(block_row + thread_row + 3) * n + col]) =
                make_float4(c30, c31, c32, c33);

        if (block_row + thread_row + 4 < m)
            *reinterpret_cast<float4*>(
                &c[(block_row + thread_row + 4) * n + col]) =
                make_float4(c40, c41, c42, c43);

        if (block_row + thread_row + 5 < m)
            *reinterpret_cast<float4*>(
                &c[(block_row + thread_row + 5) * n + col]) =
                make_float4(c50, c51, c52, c53);

        if (block_row + thread_row + 6 < m)
            *reinterpret_cast<float4*>(
                &c[(block_row + thread_row + 6) * n + col]) =
                make_float4(c60, c61, c62, c63);

        if (block_row + thread_row + 7 < m)
            *reinterpret_cast<float4*>(
                &c[(block_row + thread_row + 7) * n + col]) =
                make_float4(c70, c71, c72, c73);

    } else {
        // Generic boundary fallback. This path is not taken for the benchmark
        // sizes (256/512/1024), all of which are multiples of four.
        const int r0 = block_row + thread_row + 0;
        const int r1 = block_row + thread_row + 1;
        const int r2 = block_row + thread_row + 2;
        const int r3 = block_row + thread_row + 3;
        const int r4 = block_row + thread_row + 4;
        const int r5 = block_row + thread_row + 5;
        const int r6 = block_row + thread_row + 6;
        const int r7 = block_row + thread_row + 7;

        if (r0 < m) {
            if (col + 0 < n) c[r0*n + col + 0] = c00;
            if (col + 1 < n) c[r0*n + col + 1] = c01;
            if (col + 2 < n) c[r0*n + col + 2] = c02;
            if (col + 3 < n) c[r0*n + col + 3] = c03;
        }
        if (r1 < m) {
            if (col + 0 < n) c[r1*n + col + 0] = c10;
            if (col + 1 < n) c[r1*n + col + 1] = c11;
            if (col + 2 < n) c[r1*n + col + 2] = c12;
            if (col + 3 < n) c[r1*n + col + 3] = c13;
        }
        if (r2 < m) {
            if (col + 0 < n) c[r2*n + col + 0] = c20;
            if (col + 1 < n) c[r2*n + col + 1] = c21;
            if (col + 2 < n) c[r2*n + col + 2] = c22;
            if (col + 3 < n) c[r2*n + col + 3] = c23;
        }
        if (r3 < m) {
            if (col + 0 < n) c[r3*n + col + 0] = c30;
            if (col + 1 < n) c[r3*n + col + 1] = c31;
            if (col + 2 < n) c[r3*n + col + 2] = c32;
            if (col + 3 < n) c[r3*n + col + 3] = c33;
        }
        if (r4 < m) {
            if (col + 0 < n) c[r4*n + col + 0] = c40;
            if (col + 1 < n) c[r4*n + col + 1] = c41;
            if (col + 2 < n) c[r4*n + col + 2] = c42;
            if (col + 3 < n) c[r4*n + col + 3] = c43;
        }
        if (r5 < m) {
            if (col + 0 < n) c[r5*n + col + 0] = c50;
            if (col + 1 < n) c[r5*n + col + 1] = c51;
            if (col + 2 < n) c[r5*n + col + 2] = c52;
            if (col + 3 < n) c[r5*n + col + 3] = c53;
        }
        if (r6 < m) {
            if (col + 0 < n) c[r6*n + col + 0] = c60;
            if (col + 1 < n) c[r6*n + col + 1] = c61;
            if (col + 2 < n) c[r6*n + col + 2] = c62;
            if (col + 3 < n) c[r6*n + col + 3] = c63;
        }
        if (r7 < m) {
            if (col + 0 < n) c[r7*n + col + 0] = c70;
            if (col + 1 < n) c[r7*n + col + 1] = c71;
            if (col + 2 < n) c[r7*n + col + 2] = c72;
            if (col + 3 < n) c[r7*n + col + 3] = c73;
        }
    }
}


// Milestone 15: relaxed-register K=16 experiment.
//
// M13 and M14 both compile to:
//   72 registers/thread
//   16-byte stack frame
//   12 bytes spill stores
//   20 bytes spill loads
//
// Scalarizing the accumulator array did not change those numbers, which
// strongly suggests the four-block launch bound is the actual pressure point.
//
// This kernel is intentionally identical to the faster M13 implementation
// except for one variable:
//
//     __launch_bounds__(224, 4)  -->  __launch_bounds__(224, 3)
//
// Three-block residency gives ptxas a much larger register budget. The goal
// is to see whether it uses that freedom to eliminate local-memory spills,
// and whether the faster per-block execution outweighs the lower occupancy
// and the return of a partial second execution wave.
//
// This is an occupancy-vs-register-pressure experiment, not a new algorithm.
__global__ __launch_bounds__(224, 3)
void matmul_grid_balanced_k16_relaxed_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ __align__(16)
        float tile_a_t[kGBK16BlockK][kGBK16APhysicalM];

    __shared__ __align__(16)
        float tile_b[kGBK16BlockK][kGBBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kGBThreadsX + tx;

    const int block_row = blockIdx.y * kGBBlockM;
    const int block_col = blockIdx.x * kGBBlockN;

    const int thread_row = ty * kGBThreadTileM;
    const int thread_col = tx * kGBThreadTileN;

    float acc[kGBThreadTileM][kGBThreadTileN] = {};

    for (int k0 = 0; k0 < k; k0 += kGBK16BlockK) {

        // ---- Stage A: exactly one float4 per thread ----
        //
        // 224 threads * 4 floats = 896 floats = 56 x 16.
        const int a_linear = tid << 2;
        const int a_local_row = a_linear >> 4;   // / 16
        const int a_local_col = a_linear & 15;   // 0,4,8,12

        const int a_global_row = block_row + a_local_row;
        const int a_global_col = k0 + a_local_col;

        float4 av = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (a_global_row < m &&
            a_global_col + 3 < k &&
            (k & 3) == 0) {

            av = *reinterpret_cast<const float4*>(
                &a[a_global_row * k + a_global_col]);

        } else if (a_global_row < m) {
            if (a_global_col + 0 < k)
                av.x = a[a_global_row * k + a_global_col + 0];
            if (a_global_col + 1 < k)
                av.y = a[a_global_row * k + a_global_col + 1];
            if (a_global_col + 2 < k)
                av.z = a[a_global_row * k + a_global_col + 2];
            if (a_global_col + 3 < k)
                av.w = a[a_global_row * k + a_global_col + 3];
        }

        const int a_group = a_local_col >> 2;
        const int a_physical_row =
            a_local_row ^ (a_group * kGBThreadTileM);

        tile_a_t[a_local_col + 0][a_physical_row] = av.x;
        tile_a_t[a_local_col + 1][a_physical_row] = av.y;
        tile_a_t[a_local_col + 2][a_physical_row] = av.z;
        tile_a_t[a_local_col + 3][a_physical_row] = av.w;

        // ---- Stage B: 512 float4 values ----
        //
        // Passes 0 and 1 are complete for all seven warps:
        //   pass 0 -> rows 0..6
        //   pass 1 -> rows 7..13
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int vec_index = tid + pass * 224;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (b_global_row < k &&
                b_global_col + 3 < n &&
                (n & 3) == 0) {

                bv = *reinterpret_cast<const float4*>(
                    &b[b_global_row * n + b_global_col]);

            } else if (b_global_row < k) {
                if (b_global_col + 0 < n)
                    bv.x = b[b_global_row * n + b_global_col + 0];
                if (b_global_col + 1 < n)
                    bv.y = b[b_global_row * n + b_global_col + 1];
                if (b_global_col + 2 < n)
                    bv.z = b[b_global_row * n + b_global_col + 2];
                if (b_global_col + 3 < n)
                    bv.w = b[b_global_row * n + b_global_col + 3];
            }

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        // Rows 14 and 15 are loaded by two complete warps.
        if (tid < 64) {
            const int vec_index = 448 + tid;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (b_global_row < k &&
                b_global_col + 3 < n &&
                (n & 3) == 0) {

                bv = *reinterpret_cast<const float4*>(
                    &b[b_global_row * n + b_global_col]);

            } else if (b_global_row < k) {
                if (b_global_col + 0 < n)
                    bv.x = b[b_global_row * n + b_global_col + 0];
                if (b_global_col + 1 < n)
                    bv.y = b[b_global_row * n + b_global_col + 1];
                if (b_global_col + 2 < n)
                    bv.z = b[b_global_row * n + b_global_col + 2];
                if (b_global_col + 3 < n)
                    bv.w = b[b_global_row * n + b_global_col + 3];
            }

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        __syncthreads();

        // ---- Compute 16 K values ----
        #pragma unroll
        for (int kk = 0; kk < kGBK16BlockK; ++kk) {

            const float4 b4 =
                *reinterpret_cast<const float4*>(
                    &tile_b[kk][thread_col]);

            const int a_read_row =
                thread_row ^
                ((kk >> 2) * kGBThreadTileM);

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row]);

                acc[0][0] += a4.x * b4.x;
                acc[0][1] += a4.x * b4.y;
                acc[0][2] += a4.x * b4.z;
                acc[0][3] += a4.x * b4.w;

                acc[1][0] += a4.y * b4.x;
                acc[1][1] += a4.y * b4.y;
                acc[1][2] += a4.y * b4.z;
                acc[1][3] += a4.y * b4.w;

                acc[2][0] += a4.z * b4.x;
                acc[2][1] += a4.z * b4.y;
                acc[2][2] += a4.z * b4.z;
                acc[2][3] += a4.z * b4.w;

                acc[3][0] += a4.w * b4.x;
                acc[3][1] += a4.w * b4.y;
                acc[3][2] += a4.w * b4.z;
                acc[3][3] += a4.w * b4.w;
            }

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row + 4]);

                acc[4][0] += a4.x * b4.x;
                acc[4][1] += a4.x * b4.y;
                acc[4][2] += a4.x * b4.z;
                acc[4][3] += a4.x * b4.w;

                acc[5][0] += a4.y * b4.x;
                acc[5][1] += a4.y * b4.y;
                acc[5][2] += a4.y * b4.z;
                acc[5][3] += a4.y * b4.w;

                acc[6][0] += a4.z * b4.x;
                acc[6][1] += a4.z * b4.y;
                acc[6][2] += a4.z * b4.z;
                acc[6][3] += a4.z * b4.w;

                acc[7][0] += a4.w * b4.x;
                acc[7][1] += a4.w * b4.y;
                acc[7][2] += a4.w * b4.z;
                acc[7][3] += a4.w * b4.w;
            }
        }

        __syncthreads();
    }

    // ---- Coalesced float4 output ----
    const int col = block_col + thread_col;

    #pragma unroll
    for (int i = 0; i < kGBThreadTileM; ++i) {
        const int row = block_row + thread_row + i;

        if (row < m) {
            if (col + 3 < n && (n & 3) == 0) {
                *reinterpret_cast<float4*>(
                    &c[row * n + col]) =
                    make_float4(
                        acc[i][0],
                        acc[i][1],
                        acc[i][2],
                        acc[i][3]);
            } else {
                if (col + 0 < n) c[row * n + col + 0] = acc[i][0];
                if (col + 1 < n) c[row * n + col + 1] = acc[i][1];
                if (col + 2 < n) c[row * n + col + 2] = acc[i][2];
                if (col + 3 < n) c[row * n + col + 3] = acc[i][3];
            }
        }
    }
}

// Milestone 16: K-loop unroll sweep.
//
// M13's four-block launch target is faster at 1024 than the zero-spill
// three-block M15 variant, so four-block residency stays.
//
// M13 also fully unrolls the 16-iteration K compute loop. Full unrolling can
// increase live ranges and code size, which may contribute to its tiny spill:
//
//   72 registers/thread
//   16-byte stack frame
//   12-byte spill stores
//   20-byte spill loads
//
// These variants change only the compute-loop unroll factor:
//   * unroll8: #pragma unroll 8
//   * unroll4: #pragma unroll 4
//
// Everything else is identical to M13:
//   56x128 tile, 224 threads, K=16, four-block launch target,
//   152-block grid, XOR A layout, 64-KiB shared-memory carveout.
//
// Goal: see whether shorter compiler live ranges can remove or reduce spills
// without sacrificing the four-block residency that wins at 1024.
__global__ __launch_bounds__(224, 4)
void matmul_grid_balanced_k16_unroll8_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ __align__(16)
        float tile_a_t[kGBK16BlockK][kGBK16APhysicalM];

    __shared__ __align__(16)
        float tile_b[kGBK16BlockK][kGBBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kGBThreadsX + tx;

    const int block_row = blockIdx.y * kGBBlockM;
    const int block_col = blockIdx.x * kGBBlockN;

    const int thread_row = ty * kGBThreadTileM;
    const int thread_col = tx * kGBThreadTileN;

    float acc[kGBThreadTileM][kGBThreadTileN] = {};

    for (int k0 = 0; k0 < k; k0 += kGBK16BlockK) {

        // ---- Stage A: exactly one float4 per thread ----
        //
        // 224 threads * 4 floats = 896 floats = 56 x 16.
        const int a_linear = tid << 2;
        const int a_local_row = a_linear >> 4;   // / 16
        const int a_local_col = a_linear & 15;   // 0,4,8,12

        const int a_global_row = block_row + a_local_row;
        const int a_global_col = k0 + a_local_col;

        float4 av = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (a_global_row < m &&
            a_global_col + 3 < k &&
            (k & 3) == 0) {

            av = *reinterpret_cast<const float4*>(
                &a[a_global_row * k + a_global_col]);

        } else if (a_global_row < m) {
            if (a_global_col + 0 < k)
                av.x = a[a_global_row * k + a_global_col + 0];
            if (a_global_col + 1 < k)
                av.y = a[a_global_row * k + a_global_col + 1];
            if (a_global_col + 2 < k)
                av.z = a[a_global_row * k + a_global_col + 2];
            if (a_global_col + 3 < k)
                av.w = a[a_global_row * k + a_global_col + 3];
        }

        const int a_group = a_local_col >> 2;
        const int a_physical_row =
            a_local_row ^ (a_group * kGBThreadTileM);

        tile_a_t[a_local_col + 0][a_physical_row] = av.x;
        tile_a_t[a_local_col + 1][a_physical_row] = av.y;
        tile_a_t[a_local_col + 2][a_physical_row] = av.z;
        tile_a_t[a_local_col + 3][a_physical_row] = av.w;

        // ---- Stage B: 512 float4 values ----
        //
        // Passes 0 and 1 are complete for all seven warps:
        //   pass 0 -> rows 0..6
        //   pass 1 -> rows 7..13
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int vec_index = tid + pass * 224;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (b_global_row < k &&
                b_global_col + 3 < n &&
                (n & 3) == 0) {

                bv = *reinterpret_cast<const float4*>(
                    &b[b_global_row * n + b_global_col]);

            } else if (b_global_row < k) {
                if (b_global_col + 0 < n)
                    bv.x = b[b_global_row * n + b_global_col + 0];
                if (b_global_col + 1 < n)
                    bv.y = b[b_global_row * n + b_global_col + 1];
                if (b_global_col + 2 < n)
                    bv.z = b[b_global_row * n + b_global_col + 2];
                if (b_global_col + 3 < n)
                    bv.w = b[b_global_row * n + b_global_col + 3];
            }

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        // Rows 14 and 15 are loaded by two complete warps.
        if (tid < 64) {
            const int vec_index = 448 + tid;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (b_global_row < k &&
                b_global_col + 3 < n &&
                (n & 3) == 0) {

                bv = *reinterpret_cast<const float4*>(
                    &b[b_global_row * n + b_global_col]);

            } else if (b_global_row < k) {
                if (b_global_col + 0 < n)
                    bv.x = b[b_global_row * n + b_global_col + 0];
                if (b_global_col + 1 < n)
                    bv.y = b[b_global_row * n + b_global_col + 1];
                if (b_global_col + 2 < n)
                    bv.z = b[b_global_row * n + b_global_col + 2];
                if (b_global_col + 3 < n)
                    bv.w = b[b_global_row * n + b_global_col + 3];
            }

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        __syncthreads();

        // ---- Compute 16 K values ----
        #pragma unroll 8
        for (int kk = 0; kk < kGBK16BlockK; ++kk) {

            const float4 b4 =
                *reinterpret_cast<const float4*>(
                    &tile_b[kk][thread_col]);

            const int a_read_row =
                thread_row ^
                ((kk >> 2) * kGBThreadTileM);

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row]);

                acc[0][0] += a4.x * b4.x;
                acc[0][1] += a4.x * b4.y;
                acc[0][2] += a4.x * b4.z;
                acc[0][3] += a4.x * b4.w;

                acc[1][0] += a4.y * b4.x;
                acc[1][1] += a4.y * b4.y;
                acc[1][2] += a4.y * b4.z;
                acc[1][3] += a4.y * b4.w;

                acc[2][0] += a4.z * b4.x;
                acc[2][1] += a4.z * b4.y;
                acc[2][2] += a4.z * b4.z;
                acc[2][3] += a4.z * b4.w;

                acc[3][0] += a4.w * b4.x;
                acc[3][1] += a4.w * b4.y;
                acc[3][2] += a4.w * b4.z;
                acc[3][3] += a4.w * b4.w;
            }

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row + 4]);

                acc[4][0] += a4.x * b4.x;
                acc[4][1] += a4.x * b4.y;
                acc[4][2] += a4.x * b4.z;
                acc[4][3] += a4.x * b4.w;

                acc[5][0] += a4.y * b4.x;
                acc[5][1] += a4.y * b4.y;
                acc[5][2] += a4.y * b4.z;
                acc[5][3] += a4.y * b4.w;

                acc[6][0] += a4.z * b4.x;
                acc[6][1] += a4.z * b4.y;
                acc[6][2] += a4.z * b4.z;
                acc[6][3] += a4.z * b4.w;

                acc[7][0] += a4.w * b4.x;
                acc[7][1] += a4.w * b4.y;
                acc[7][2] += a4.w * b4.z;
                acc[7][3] += a4.w * b4.w;
            }
        }

        __syncthreads();
    }

    // ---- Coalesced float4 output ----
    const int col = block_col + thread_col;

    #pragma unroll
    for (int i = 0; i < kGBThreadTileM; ++i) {
        const int row = block_row + thread_row + i;

        if (row < m) {
            if (col + 3 < n && (n & 3) == 0) {
                *reinterpret_cast<float4*>(
                    &c[row * n + col]) =
                    make_float4(
                        acc[i][0],
                        acc[i][1],
                        acc[i][2],
                        acc[i][3]);
            } else {
                if (col + 0 < n) c[row * n + col + 0] = acc[i][0];
                if (col + 1 < n) c[row * n + col + 1] = acc[i][1];
                if (col + 2 < n) c[row * n + col + 2] = acc[i][2];
                if (col + 3 < n) c[row * n + col + 3] = acc[i][3];
            }
        }
    }
}

__global__ __launch_bounds__(224, 4)
void matmul_grid_balanced_k16_unroll4_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {

    __shared__ __align__(16)
        float tile_a_t[kGBK16BlockK][kGBK16APhysicalM];

    __shared__ __align__(16)
        float tile_b[kGBK16BlockK][kGBBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kGBThreadsX + tx;

    const int block_row = blockIdx.y * kGBBlockM;
    const int block_col = blockIdx.x * kGBBlockN;

    const int thread_row = ty * kGBThreadTileM;
    const int thread_col = tx * kGBThreadTileN;

    float acc[kGBThreadTileM][kGBThreadTileN] = {};

    for (int k0 = 0; k0 < k; k0 += kGBK16BlockK) {

        // ---- Stage A: exactly one float4 per thread ----
        //
        // 224 threads * 4 floats = 896 floats = 56 x 16.
        const int a_linear = tid << 2;
        const int a_local_row = a_linear >> 4;   // / 16
        const int a_local_col = a_linear & 15;   // 0,4,8,12

        const int a_global_row = block_row + a_local_row;
        const int a_global_col = k0 + a_local_col;

        float4 av = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (a_global_row < m &&
            a_global_col + 3 < k &&
            (k & 3) == 0) {

            av = *reinterpret_cast<const float4*>(
                &a[a_global_row * k + a_global_col]);

        } else if (a_global_row < m) {
            if (a_global_col + 0 < k)
                av.x = a[a_global_row * k + a_global_col + 0];
            if (a_global_col + 1 < k)
                av.y = a[a_global_row * k + a_global_col + 1];
            if (a_global_col + 2 < k)
                av.z = a[a_global_row * k + a_global_col + 2];
            if (a_global_col + 3 < k)
                av.w = a[a_global_row * k + a_global_col + 3];
        }

        const int a_group = a_local_col >> 2;
        const int a_physical_row =
            a_local_row ^ (a_group * kGBThreadTileM);

        tile_a_t[a_local_col + 0][a_physical_row] = av.x;
        tile_a_t[a_local_col + 1][a_physical_row] = av.y;
        tile_a_t[a_local_col + 2][a_physical_row] = av.z;
        tile_a_t[a_local_col + 3][a_physical_row] = av.w;

        // ---- Stage B: 512 float4 values ----
        //
        // Passes 0 and 1 are complete for all seven warps:
        //   pass 0 -> rows 0..6
        //   pass 1 -> rows 7..13
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int vec_index = tid + pass * 224;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (b_global_row < k &&
                b_global_col + 3 < n &&
                (n & 3) == 0) {

                bv = *reinterpret_cast<const float4*>(
                    &b[b_global_row * n + b_global_col]);

            } else if (b_global_row < k) {
                if (b_global_col + 0 < n)
                    bv.x = b[b_global_row * n + b_global_col + 0];
                if (b_global_col + 1 < n)
                    bv.y = b[b_global_row * n + b_global_col + 1];
                if (b_global_col + 2 < n)
                    bv.z = b[b_global_row * n + b_global_col + 2];
                if (b_global_col + 3 < n)
                    bv.w = b[b_global_row * n + b_global_col + 3];
            }

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        // Rows 14 and 15 are loaded by two complete warps.
        if (tid < 64) {
            const int vec_index = 448 + tid;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (b_global_row < k &&
                b_global_col + 3 < n &&
                (n & 3) == 0) {

                bv = *reinterpret_cast<const float4*>(
                    &b[b_global_row * n + b_global_col]);

            } else if (b_global_row < k) {
                if (b_global_col + 0 < n)
                    bv.x = b[b_global_row * n + b_global_col + 0];
                if (b_global_col + 1 < n)
                    bv.y = b[b_global_row * n + b_global_col + 1];
                if (b_global_col + 2 < n)
                    bv.z = b[b_global_row * n + b_global_col + 2];
                if (b_global_col + 3 < n)
                    bv.w = b[b_global_row * n + b_global_col + 3];
            }

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        __syncthreads();

        // ---- Compute 16 K values ----
        #pragma unroll 4
        for (int kk = 0; kk < kGBK16BlockK; ++kk) {

            const float4 b4 =
                *reinterpret_cast<const float4*>(
                    &tile_b[kk][thread_col]);

            const int a_read_row =
                thread_row ^
                ((kk >> 2) * kGBThreadTileM);

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row]);

                acc[0][0] += a4.x * b4.x;
                acc[0][1] += a4.x * b4.y;
                acc[0][2] += a4.x * b4.z;
                acc[0][3] += a4.x * b4.w;

                acc[1][0] += a4.y * b4.x;
                acc[1][1] += a4.y * b4.y;
                acc[1][2] += a4.y * b4.z;
                acc[1][3] += a4.y * b4.w;

                acc[2][0] += a4.z * b4.x;
                acc[2][1] += a4.z * b4.y;
                acc[2][2] += a4.z * b4.z;
                acc[2][3] += a4.z * b4.w;

                acc[3][0] += a4.w * b4.x;
                acc[3][1] += a4.w * b4.y;
                acc[3][2] += a4.w * b4.z;
                acc[3][3] += a4.w * b4.w;
            }

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row + 4]);

                acc[4][0] += a4.x * b4.x;
                acc[4][1] += a4.x * b4.y;
                acc[4][2] += a4.x * b4.z;
                acc[4][3] += a4.x * b4.w;

                acc[5][0] += a4.y * b4.x;
                acc[5][1] += a4.y * b4.y;
                acc[5][2] += a4.y * b4.z;
                acc[5][3] += a4.y * b4.w;

                acc[6][0] += a4.z * b4.x;
                acc[6][1] += a4.z * b4.y;
                acc[6][2] += a4.z * b4.z;
                acc[6][3] += a4.z * b4.w;

                acc[7][0] += a4.w * b4.x;
                acc[7][1] += a4.w * b4.y;
                acc[7][2] += a4.w * b4.z;
                acc[7][3] += a4.w * b4.w;
            }
        }

        __syncthreads();
    }

    // ---- Coalesced float4 output ----
    const int col = block_col + thread_col;

    #pragma unroll
    for (int i = 0; i < kGBThreadTileM; ++i) {
        const int row = block_row + thread_row + i;

        if (row < m) {
            if (col + 3 < n && (n & 3) == 0) {
                *reinterpret_cast<float4*>(
                    &c[row * n + col]) =
                    make_float4(
                        acc[i][0],
                        acc[i][1],
                        acc[i][2],
                        acc[i][3]);
            } else {
                if (col + 0 < n) c[row * n + col + 0] = acc[i][0];
                if (col + 1 < n) c[row * n + col + 1] = acc[i][1];
                if (col + 2 < n) c[row * n + col + 2] = acc[i][2];
                if (col + 3 < n) c[row * n + col + 3] = acc[i][3];
            }
        }
    }
}

// Milestone 17: exact-1024 specialization.
//
// M13 remains the baseline. These kernels preserve its 56x128 / 224-thread /
// K16 / four-block-residency design but specialize M=N=K=1024.
//
// Removed from the device hot path:
//   * runtime m/n/k kernel arguments
//   * all K-bound checks
//   * all N/column-bound checks
//   * scalar fallback loads/stores for non-vector-aligned dimensions
//
// The only edge is the final 16 rows. It is handled with warp-uniform tests:
//   A stage: tid < 64
//   C store: ty < 2
//
// Two variants are tested under a balanced controlled benchmark.
constexpr int kM17N = 1024;
constexpr int kM17GridX = 8;
constexpr int kM17GridY = 19;
constexpr int kM17FullBlockRows = 18;

__global__ __launch_bounds__(224, 4)
void matmul_m17_1024_full_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c) {

    __shared__ __align__(16)
        float tile_a_t[kGBK16BlockK][kGBK16APhysicalM];

    __shared__ __align__(16)
        float tile_b[kGBK16BlockK][kGBBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kGBThreadsX + tx;

    const int block_row = blockIdx.y * kGBBlockM;
    const int block_col = blockIdx.x * kGBBlockN;

    const int thread_row = ty * kGBThreadTileM;
    const int thread_col = tx * kGBThreadTileN;

    float acc[kGBThreadTileM][kGBThreadTileN] = {};

    #pragma unroll 1
    for (int k0 = 0; k0 < kM17N; k0 += kGBK16BlockK) {

        // ---- Stage A: exactly one float4 per thread ----
        //
        // 224 threads * 4 floats = 896 floats = 56 x 16.
        const int a_linear = tid << 2;
        const int a_local_row = a_linear >> 4;   // / 16
        const int a_local_col = a_linear & 15;   // 0,4,8,12

        const int a_global_row = block_row + a_local_row;
        const int a_global_col = k0 + a_local_col;

        float4 av = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        // All K positions are valid for K=1024.
        // Only the final 56-row output tile needs an A-row guard.
        if (blockIdx.y < kM17FullBlockRows || tid < 64) {
            av = *reinterpret_cast<const float4*>(
                &a[a_global_row * kM17N + a_global_col]);
        }

        const int a_group = a_local_col >> 2;
        const int a_physical_row =
            a_local_row ^ (a_group * kGBThreadTileM);

        tile_a_t[a_local_col + 0][a_physical_row] = av.x;
        tile_a_t[a_local_col + 1][a_physical_row] = av.y;
        tile_a_t[a_local_col + 2][a_physical_row] = av.z;
        tile_a_t[a_local_col + 3][a_physical_row] = av.w;

        // ---- Stage B: 512 float4 values ----
        //
        // Passes 0 and 1 are complete for all seven warps:
        //   pass 0 -> rows 0..6
        //   pass 1 -> rows 7..13
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int vec_index = tid + pass * 224;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            const float4 bv =
                *reinterpret_cast<const float4*>(
                    &b[b_global_row * kM17N + b_global_col]);

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        // Rows 14 and 15 are loaded by two complete warps.
        if (tid < 64) {
            const int vec_index = 448 + tid;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            const float4 bv =
                *reinterpret_cast<const float4*>(
                    &b[b_global_row * kM17N + b_global_col]);

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        __syncthreads();

        // ---- Compute 16 K values ----
        #pragma unroll
        for (int kk = 0; kk < kGBK16BlockK; ++kk) {

            const float4 b4 =
                *reinterpret_cast<const float4*>(
                    &tile_b[kk][thread_col]);

            const int a_read_row =
                thread_row ^
                ((kk >> 2) * kGBThreadTileM);

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row]);

                acc[0][0] += a4.x * b4.x;
                acc[0][1] += a4.x * b4.y;
                acc[0][2] += a4.x * b4.z;
                acc[0][3] += a4.x * b4.w;

                acc[1][0] += a4.y * b4.x;
                acc[1][1] += a4.y * b4.y;
                acc[1][2] += a4.y * b4.z;
                acc[1][3] += a4.y * b4.w;

                acc[2][0] += a4.z * b4.x;
                acc[2][1] += a4.z * b4.y;
                acc[2][2] += a4.z * b4.z;
                acc[2][3] += a4.z * b4.w;

                acc[3][0] += a4.w * b4.x;
                acc[3][1] += a4.w * b4.y;
                acc[3][2] += a4.w * b4.z;
                acc[3][3] += a4.w * b4.w;
            }

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row + 4]);

                acc[4][0] += a4.x * b4.x;
                acc[4][1] += a4.x * b4.y;
                acc[4][2] += a4.x * b4.z;
                acc[4][3] += a4.x * b4.w;

                acc[5][0] += a4.y * b4.x;
                acc[5][1] += a4.y * b4.y;
                acc[5][2] += a4.y * b4.z;
                acc[5][3] += a4.y * b4.w;

                acc[6][0] += a4.z * b4.x;
                acc[6][1] += a4.z * b4.y;
                acc[6][2] += a4.z * b4.z;
                acc[6][3] += a4.z * b4.w;

                acc[7][0] += a4.w * b4.x;
                acc[7][1] += a4.w * b4.y;
                acc[7][2] += a4.w * b4.z;
                acc[7][3] += a4.w * b4.w;
            }
        }

        __syncthreads();
    }

    // ---- Specialized output ----
    // Eight 128-column tiles cover all 1024 columns exactly.
    // For the last block-row, ty=0 and ty=1 cover rows 1008..1023.
    if (blockIdx.y < kM17FullBlockRows || ty < 2) {
        const int col = block_col + thread_col;
        const int row0 = block_row + thread_row;

        *reinterpret_cast<float4*>(&c[(row0 + 0) * kM17N + col]) =
            make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 1) * kM17N + col]) =
            make_float4(acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 2) * kM17N + col]) =
            make_float4(acc[2][0], acc[2][1], acc[2][2], acc[2][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 3) * kM17N + col]) =
            make_float4(acc[3][0], acc[3][1], acc[3][2], acc[3][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 4) * kM17N + col]) =
            make_float4(acc[4][0], acc[4][1], acc[4][2], acc[4][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 5) * kM17N + col]) =
            make_float4(acc[5][0], acc[5][1], acc[5][2], acc[5][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 6) * kM17N + col]) =
            make_float4(acc[6][0], acc[6][1], acc[6][2], acc[6][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 7) * kM17N + col]) =
            make_float4(acc[7][0], acc[7][1], acc[7][2], acc[7][3]);
    }
}

__global__ __launch_bounds__(224, 4)
void matmul_m17_1024_unroll8_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c) {

    __shared__ __align__(16)
        float tile_a_t[kGBK16BlockK][kGBK16APhysicalM];

    __shared__ __align__(16)
        float tile_b[kGBK16BlockK][kGBBlockN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kGBThreadsX + tx;

    const int block_row = blockIdx.y * kGBBlockM;
    const int block_col = blockIdx.x * kGBBlockN;

    const int thread_row = ty * kGBThreadTileM;
    const int thread_col = tx * kGBThreadTileN;

    float acc[kGBThreadTileM][kGBThreadTileN] = {};

    #pragma unroll 1
    for (int k0 = 0; k0 < kM17N; k0 += kGBK16BlockK) {

        // ---- Stage A: exactly one float4 per thread ----
        //
        // 224 threads * 4 floats = 896 floats = 56 x 16.
        const int a_linear = tid << 2;
        const int a_local_row = a_linear >> 4;   // / 16
        const int a_local_col = a_linear & 15;   // 0,4,8,12

        const int a_global_row = block_row + a_local_row;
        const int a_global_col = k0 + a_local_col;

        float4 av = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        // All K positions are valid for K=1024.
        // Only the final 56-row output tile needs an A-row guard.
        if (blockIdx.y < kM17FullBlockRows || tid < 64) {
            av = *reinterpret_cast<const float4*>(
                &a[a_global_row * kM17N + a_global_col]);
        }

        const int a_group = a_local_col >> 2;
        const int a_physical_row =
            a_local_row ^ (a_group * kGBThreadTileM);

        tile_a_t[a_local_col + 0][a_physical_row] = av.x;
        tile_a_t[a_local_col + 1][a_physical_row] = av.y;
        tile_a_t[a_local_col + 2][a_physical_row] = av.z;
        tile_a_t[a_local_col + 3][a_physical_row] = av.w;

        // ---- Stage B: 512 float4 values ----
        //
        // Passes 0 and 1 are complete for all seven warps:
        //   pass 0 -> rows 0..6
        //   pass 1 -> rows 7..13
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int vec_index = tid + pass * 224;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            const float4 bv =
                *reinterpret_cast<const float4*>(
                    &b[b_global_row * kM17N + b_global_col]);

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        // Rows 14 and 15 are loaded by two complete warps.
        if (tid < 64) {
            const int vec_index = 448 + tid;
            const int b_local_row = vec_index >> 5;
            const int b_local_col = (vec_index & 31) << 2;

            const int b_global_row = k0 + b_local_row;
            const int b_global_col = block_col + b_local_col;

            const float4 bv =
                *reinterpret_cast<const float4*>(
                    &b[b_global_row * kM17N + b_global_col]);

            *reinterpret_cast<float4*>(
                &tile_b[b_local_row][b_local_col]) = bv;
        }

        __syncthreads();

        // ---- Compute 16 K values ----
        #pragma unroll 8
        for (int kk = 0; kk < kGBK16BlockK; ++kk) {

            const float4 b4 =
                *reinterpret_cast<const float4*>(
                    &tile_b[kk][thread_col]);

            const int a_read_row =
                thread_row ^
                ((kk >> 2) * kGBThreadTileM);

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row]);

                acc[0][0] += a4.x * b4.x;
                acc[0][1] += a4.x * b4.y;
                acc[0][2] += a4.x * b4.z;
                acc[0][3] += a4.x * b4.w;

                acc[1][0] += a4.y * b4.x;
                acc[1][1] += a4.y * b4.y;
                acc[1][2] += a4.y * b4.z;
                acc[1][3] += a4.y * b4.w;

                acc[2][0] += a4.z * b4.x;
                acc[2][1] += a4.z * b4.y;
                acc[2][2] += a4.z * b4.z;
                acc[2][3] += a4.z * b4.w;

                acc[3][0] += a4.w * b4.x;
                acc[3][1] += a4.w * b4.y;
                acc[3][2] += a4.w * b4.z;
                acc[3][3] += a4.w * b4.w;
            }

            {
                const float4 a4 =
                    *reinterpret_cast<const float4*>(
                        &tile_a_t[kk][a_read_row + 4]);

                acc[4][0] += a4.x * b4.x;
                acc[4][1] += a4.x * b4.y;
                acc[4][2] += a4.x * b4.z;
                acc[4][3] += a4.x * b4.w;

                acc[5][0] += a4.y * b4.x;
                acc[5][1] += a4.y * b4.y;
                acc[5][2] += a4.y * b4.z;
                acc[5][3] += a4.y * b4.w;

                acc[6][0] += a4.z * b4.x;
                acc[6][1] += a4.z * b4.y;
                acc[6][2] += a4.z * b4.z;
                acc[6][3] += a4.z * b4.w;

                acc[7][0] += a4.w * b4.x;
                acc[7][1] += a4.w * b4.y;
                acc[7][2] += a4.w * b4.z;
                acc[7][3] += a4.w * b4.w;
            }
        }

        __syncthreads();
    }

    // ---- Specialized output ----
    // Eight 128-column tiles cover all 1024 columns exactly.
    // For the last block-row, ty=0 and ty=1 cover rows 1008..1023.
    if (blockIdx.y < kM17FullBlockRows || ty < 2) {
        const int col = block_col + thread_col;
        const int row0 = block_row + thread_row;

        *reinterpret_cast<float4*>(&c[(row0 + 0) * kM17N + col]) =
            make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 1) * kM17N + col]) =
            make_float4(acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 2) * kM17N + col]) =
            make_float4(acc[2][0], acc[2][1], acc[2][2], acc[2][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 3) * kM17N + col]) =
            make_float4(acc[3][0], acc[3][1], acc[3][2], acc[3][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 4) * kM17N + col]) =
            make_float4(acc[4][0], acc[4][1], acc[4][2], acc[4][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 5) * kM17N + col]) =
            make_float4(acc[5][0], acc[5][1], acc[5][2], acc[5][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 6) * kM17N + col]) =
            make_float4(acc[6][0], acc[6][1], acc[6][2], acc[6][3]);
        *reinterpret_cast<float4*>(&c[(row0 + 7) * kM17N + col]) =
            make_float4(acc[7][0], acc[7][1], acc[7][2], acc[7][3]);
    }
}

}  // namespace

void matmul_cpu(
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k) {

    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;

            for (int inner = 0; inner < k; ++inner) {
                sum += a[row * k + inner] * b[inner * n + col];
            }

            c[row * n + col] = sum;
        }
    }
}

float benchmark_matmul_naive_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(kNaiveBlockX, kNaiveBlockY);
    const dim3 grid(
        static_cast<unsigned int>((n + kNaiveBlockX - 1) / kNaiveBlockX),
        static_cast<unsigned int>((m + kNaiveBlockY - 1) / kNaiveBlockY));

    return benchmark_kernel(
        [&]() {
            matmul_naive_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}

float benchmark_matmul_tiled_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int tile_size,
    int warmup_iterations,
    int benchmark_iterations) {

    switch (tile_size) {
        case 8:
            return benchmark_tiled_impl<8>(
                d_a, d_b, d_c, m, n, k,
                warmup_iterations, benchmark_iterations);

        case 16:
            return benchmark_tiled_impl<16>(
                d_a, d_b, d_c, m, n, k,
                warmup_iterations, benchmark_iterations);

        case 32:
            return benchmark_tiled_impl<32>(
                d_a, d_b, d_c, m, n, k,
                warmup_iterations, benchmark_iterations);

        default:
            throw std::invalid_argument(
                "Supported tile sizes are 8, 16, and 32.");
    }
}


float benchmark_matmul_register_tiled_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(kRegThreadsX, kRegThreadsY);
    const dim3 grid(
        static_cast<unsigned int>((n + kRegBlockN - 1) / kRegBlockN),
        static_cast<unsigned int>((m + kRegBlockM - 1) / kRegBlockM));

    return benchmark_kernel(
        [&]() {
            matmul_register_tiled_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}



float benchmark_matmul_warp_coalesced_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(kWarpThreadsX, kWarpThreadsY);

    const dim3 grid(
        static_cast<unsigned int>(
            (n + kWarpBlockN - 1) / kWarpBlockN),
        static_cast<unsigned int>(
            (m + kWarpBlockM - 1) / kWarpBlockM));

    return benchmark_kernel(
        [&]() {
            matmul_warp_coalesced_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}



float benchmark_matmul_warp_swizzled_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(kWarpThreadsX, kWarpThreadsY);

    const dim3 grid(
        static_cast<unsigned int>(
            (n + kWarpBlockN - 1) / kWarpBlockN),
        static_cast<unsigned int>(
            (m + kWarpBlockM - 1) / kWarpBlockM));

    return benchmark_kernel(
        [&]() {
            matmul_warp_swizzled_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}



float benchmark_matmul_swizzled_regbudget_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(kWarpThreadsX, kWarpThreadsY);

    const dim3 grid(
        static_cast<unsigned int>(
            (n + kWarpBlockN - 1) / kWarpBlockN),
        static_cast<unsigned int>(
            (m + kWarpBlockM - 1) / kWarpBlockM));

    return benchmark_kernel(
        [&]() {
            matmul_swizzled_regbudget_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}



float benchmark_matmul_2d_register_tile_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(k2DThreadsX, k2DThreadsY);

    const dim3 grid(
        static_cast<unsigned int>(
            (n + k2DBlockN - 1) / k2DBlockN),
        static_cast<unsigned int>(
            (m + k2DBlockM - 1) / k2DBlockM));

    return benchmark_kernel(
        [&]() {
            matmul_2d_register_tile_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}



float benchmark_matmul_2d_padded_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(k2DThreadsX, k2DThreadsY);

    const dim3 grid(
        static_cast<unsigned int>(
            (n + k2DBlockN - 1) / k2DBlockN),
        static_cast<unsigned int>(
            (m + k2DBlockM - 1) / k2DBlockM));

    return benchmark_kernel(
        [&]() {
            matmul_2d_padded_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}



float benchmark_matmul_2d_padded_regbudget_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(k2DThreadsX, k2DThreadsY);

    const dim3 grid(
        static_cast<unsigned int>(
            (n + k2DBlockN - 1) / k2DBlockN),
        static_cast<unsigned int>(
            (m + k2DBlockM - 1) / k2DBlockM));

    return benchmark_kernel(
        [&]() {
            matmul_2d_padded_regbudget_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}



float benchmark_matmul_grid_balanced_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(kGBThreadsX, kGBThreadsY);

    const dim3 grid(
        static_cast<unsigned int>(
            (n + kGBBlockN - 1) / kGBBlockN),
        static_cast<unsigned int>(
            (m + kGBBlockM - 1) / kGBBlockM));

    return benchmark_kernel(
        [&]() {
            matmul_grid_balanced_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}



float benchmark_matmul_grid_balanced_k16_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(kGBThreadsX, kGBThreadsY);

    const dim3 grid(
        static_cast<unsigned int>(
            (n + kGBBlockN - 1) / kGBBlockN),
        static_cast<unsigned int>(
            (m + kGBBlockM - 1) / kGBBlockM));

    // Turing supports a 64-KiB shared-memory carveout. This K=16 tile uses
    // 12 KiB/block, so four blocks need 48 KiB. Prefer the larger shared
    // carveout to avoid shared-memory capacity becoming the residency limit.
    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_grid_balanced_k16_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    return benchmark_kernel(
        [&]() {
            matmul_grid_balanced_k16_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}



float benchmark_matmul_grid_balanced_k16_scalar_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(kGBThreadsX, kGBThreadsY);

    const dim3 grid(
        static_cast<unsigned int>(
            (n + kGBBlockN - 1) / kGBBlockN),
        static_cast<unsigned int>(
            (m + kGBBlockM - 1) / kGBBlockM));

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_grid_balanced_k16_scalar_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    return benchmark_kernel(
        [&]() {
            matmul_grid_balanced_k16_scalar_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}



float benchmark_matmul_grid_balanced_k16_relaxed_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(kGBThreadsX, kGBThreadsY);

    const dim3 grid(
        static_cast<unsigned int>(
            (n + kGBBlockN - 1) / kGBBlockN),
        static_cast<unsigned int>(
            (m + kGBBlockM - 1) / kGBBlockM));

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_grid_balanced_k16_relaxed_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    return benchmark_kernel(
        [&]() {
            matmul_grid_balanced_k16_relaxed_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}



float benchmark_matmul_grid_balanced_k16_unroll8_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(kGBThreadsX, kGBThreadsY);
    const dim3 grid(
        static_cast<unsigned int>((n + kGBBlockN - 1) / kGBBlockN),
        static_cast<unsigned int>((m + kGBBlockM - 1) / kGBBlockM));

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_grid_balanced_k16_unroll8_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    return benchmark_kernel(
        [&]() {
            matmul_grid_balanced_k16_unroll8_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}


float benchmark_matmul_grid_balanced_k16_unroll4_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    const dim3 block(kGBThreadsX, kGBThreadsY);
    const dim3 grid(
        static_cast<unsigned int>((n + kGBBlockN - 1) / kGBBlockN),
        static_cast<unsigned int>((m + kGBBlockM - 1) / kGBBlockM));

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_grid_balanced_k16_unroll4_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    return benchmark_kernel(
        [&]() {
            matmul_grid_balanced_k16_unroll4_kernel
                <<<grid, block>>>(d_a, d_b, d_c, m, n, k);
        },
        warmup_iterations,
        benchmark_iterations);
}


float benchmark_matmul_m17_1024_full_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    if (m != kM17N || n != kM17N || k != kM17N) {
        throw std::invalid_argument(
            "M17 specialized kernel requires M=N=K=1024");
    }

    const dim3 block(kGBThreadsX, kGBThreadsY);
    const dim3 grid(kM17GridX, kM17GridY);

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_m17_1024_full_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    return benchmark_kernel(
        [&]() {
            matmul_m17_1024_full_kernel<<<grid, block>>>(
                d_a, d_b, d_c);
        },
        warmup_iterations,
        benchmark_iterations);
}

float benchmark_matmul_m17_1024_unroll8_cuda(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    if (m != kM17N || n != kM17N || k != kM17N) {
        throw std::invalid_argument(
            "M17 specialized kernel requires M=N=K=1024");
    }

    const dim3 block(kGBThreadsX, kGBThreadsY);
    const dim3 grid(kM17GridX, kM17GridY);

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_m17_1024_unroll8_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    return benchmark_kernel(
        [&]() {
            matmul_m17_1024_unroll8_kernel<<<grid, block>>>(
                d_a, d_b, d_c);
        },
        warmup_iterations,
        benchmark_iterations);
}

bool allclose(
    const std::vector<float>& expected,
    const std::vector<float>& actual,
    float atol,
    float rtol,
    std::size_t* first_bad_index) {

    if (expected.size() != actual.size()) {
        if (first_bad_index != nullptr) {
            *first_bad_index = 0;
        }
        return false;
    }

    for (std::size_t i = 0; i < expected.size(); ++i) {
        const float allowed =
            atol + rtol * std::abs(expected[i]);

        if (!benchmark_error_within_tolerance(std::abs(expected[i] - actual[i]), allowed)) {
            if (first_bad_index != nullptr) {
                *first_bad_index = i;
            }
            return false;
        }
    }

    return true;
}
