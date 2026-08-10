#include "wmma_matmul.hpp"
#include "cuda_check.hpp"

#include <cuda_runtime.h>
#include <mma.h>

#include <stdexcept>

namespace {

using namespace nvcuda;

constexpr int kM18N = 1024;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 8;
constexpr int kWarpsM = 2;
constexpr int kWarpsN = 4;
constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;
constexpr int kBlockM = kWarpsM * kWmmaM;  // 32 rows
constexpr int kBlockN = kWarpsN * kWmmaN;  // 64 columns

// Milestone 18: correctness-first Tensor Core baseline.
//
// One warp computes one 16x16 output tile using WMMA. Eight warps form a
// 32x64 output block. For the exact 1024x1024x1024 problem every WMMA tile is
// in bounds, so all lanes in every warp execute the same WMMA operations.
//
// Inputs are FP16 and accumulation/output are FP32. A and B are row-major.
// This intentionally loads fragments directly from global memory. Later
// milestones can add cooperative shared-memory staging/reuse after this
// baseline is proven correct on the T4.
__global__ void matmul_m18_wmma_baseline_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    float* __restrict__ c) {

#if __CUDA_ARCH__ >= 700
    const int warp_id = threadIdx.x / kWarpSize;
    const int warp_m = warp_id / kWarpsN;
    const int warp_n = warp_id % kWarpsN;

    const int row =
        static_cast<int>(blockIdx.y) * kBlockM + warp_m * kWmmaM;
    const int col =
        static_cast<int>(blockIdx.x) * kBlockN + warp_n * kWmmaN;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float>
        c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    #pragma unroll 1
    for (int k0 = 0; k0 < kM18N; k0 += kWmmaK) {
        wmma::fragment<
            wmma::matrix_a,
            kWmmaM,
            kWmmaN,
            kWmmaK,
            __half,
            wmma::row_major> a_frag;

        wmma::fragment<
            wmma::matrix_b,
            kWmmaM,
            kWmmaN,
            kWmmaK,
            __half,
            wmma::row_major> b_frag;

        const __half* a_ptr = &a[row * kM18N + k0];
        const __half* b_ptr = &b[k0 * kM18N + col];

        wmma::load_matrix_sync(a_frag, a_ptr, kM18N);
        wmma::load_matrix_sync(b_frag, b_ptr, kM18N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    float* c_ptr = &c[row * kM18N + col];
    wmma::store_matrix_sync(
        c_ptr,
        c_frag,
        kM18N,
        wmma::mem_row_major);
#else
    (void)a;
    (void)b;
    (void)c;
#endif
}

// Milestone 19: shared-memory-staged Tensor Core GEMM.
//
// M18 makes each warp load its A/B WMMA fragments directly from global
// memory. That duplicates A across the four N-warps and B across the two
// M-warps in each 32x64 output block.
//
// M19 preserves the same 32x64 / 8-warp output geometry, but processes K in
// 64-wide block tiles. Each 256-thread block cooperatively stages exactly:
//   A: 32x64 half values (4 KiB)
//   B: 64x64 half values (8 KiB)
// into shared memory, then reuses them for four 16x16x16 WMMA steps.
//
// Shared leading dimension 72 adds an 8-half (16-byte) skew. 72 is still a
// valid WMMA leading dimension for half (multiple of 8), and all fragment
// starting addresses remain 32-byte aligned because warp row/K offsets are
// multiples of 16 rows/elements.
constexpr int kM19BlockK = 64;
constexpr int kM19SharedLd = 72;

__global__ __launch_bounds__(256, 4)
void matmul_m19_wmma_shared_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    float* __restrict__ c) {

#if __CUDA_ARCH__ >= 700
    __shared__ __align__(32) __half a_shared[kBlockM][kM19SharedLd];
    __shared__ __align__(32) __half b_shared[kM19BlockK][kM19SharedLd];

    const int tid = threadIdx.x;
    const int warp_id = tid / kWarpSize;
    const int warp_m = warp_id / kWarpsN;
    const int warp_n = warp_id % kWarpsN;

    const int block_row = static_cast<int>(blockIdx.y) * kBlockM;
    const int block_col = static_cast<int>(blockIdx.x) * kBlockN;

    const int warp_row = warp_m * kWmmaM;
    const int warp_col = warp_n * kWmmaN;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float>
        c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    #pragma unroll 1
    for (int k0 = 0; k0 < kM18N; k0 += kM19BlockK) {
        // ---- Cooperative A stage: 32x64 ----
        // 32*64 half = 256 sixteen-byte vectors: exactly one vector/thread.
        const int a_vec = tid;
        const int a_row = a_vec >> 3;          // / 8 vectors per 64-half row
        const int a_col = (a_vec & 7) << 3;    // * 8 half values

        const uint4 a4 = *reinterpret_cast<const uint4*>(
            &a[(block_row + a_row) * kM18N + k0 + a_col]);

        *reinterpret_cast<uint4*>(&a_shared[a_row][a_col]) = a4;

        // ---- Cooperative B stage: 64x64 ----
        // 64*64 half = 512 sixteen-byte vectors: two vectors/thread.
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int b_vec = tid + pass * 256;
            const int b_row = b_vec >> 3;
            const int b_col = (b_vec & 7) << 3;

            const uint4 b4 = *reinterpret_cast<const uint4*>(
                &b[(k0 + b_row) * kM18N + block_col + b_col]);

            *reinterpret_cast<uint4*>(&b_shared[b_row][b_col]) = b4;
        }

        __syncthreads();

        // Four Tensor Core MMA steps reuse the staged block tile.
        #pragma unroll
        for (int kk = 0; kk < kM19BlockK; kk += kWmmaK) {
            wmma::fragment<
                wmma::matrix_a,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major> a_frag;

            wmma::fragment<
                wmma::matrix_b,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major> b_frag;

            const __half* a_ptr = &a_shared[warp_row][kk];
            const __half* b_ptr = &b_shared[kk][warp_col];

            wmma::load_matrix_sync(a_frag, a_ptr, kM19SharedLd);
            wmma::load_matrix_sync(b_frag, b_ptr, kM19SharedLd);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }

        __syncthreads();
    }

    const int row = block_row + warp_row;
    const int col = block_col + warp_col;
    float* c_ptr = &c[row * kM18N + col];

    wmma::store_matrix_sync(
        c_ptr,
        c_frag,
        kM18N,
        wmma::mem_row_major);
#else
    (void)a;
    (void)b;
    (void)c;
#endif
}

// Milestone 21: paired-output WMMA tuning pass.
//
// M19 is dominated by MIO/shared-memory stalls. M21 keeps K=64 staging but
// doubles useful Tensor Core work per A fragment:
//
//   * block output: 64x128
//   * 16 warps / 512 threads
//   * each warp computes 16x32 = two adjacent 16x16 accumulator tiles
//   * one A fragment is reused across two B fragments/MMAs
//
// Relative to M19 for the whole 1024x1024 problem:
//   * block count falls 512 -> 128
//   * global/shared staging traffic is approximately halved
//   * shared WMMA fragment-load count per output tile is reduced
//
// __launch_bounds__(512, 2) asks ptxas to preserve two 512-thread blocks per
// SM (32 warps total) when register pressure permits.
constexpr int kM21WarpsM = 4;
constexpr int kM21WarpPairsN = 4;
constexpr int kM21WarpsPerBlock = kM21WarpsM * kM21WarpPairsN; // 16
constexpr int kM21BlockM = kM21WarpsM * kWmmaM;                 // 64
constexpr int kM21BlockN = kM21WarpPairsN * 2 * kWmmaN;        // 128
constexpr int kM21BlockK = 64;
constexpr int kM21ASharedLd = 72;   // 64 logical half + 8-half skew
constexpr int kM21BSharedLd = 136;  // 128 logical half + 8-half skew

__global__ __launch_bounds__(512, 2)
void matmul_m21_wmma_pair2_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    float* __restrict__ c) {

#if __CUDA_ARCH__ >= 700
    __shared__ __align__(32)
        __half a_shared[kM21BlockM][kM21ASharedLd];

    __shared__ __align__(32)
        __half b_shared[kM21BlockK][kM21BSharedLd];

    const int tid = threadIdx.x;
    const int warp_id = tid / kWarpSize;

    const int warp_m =
        warp_id / kM21WarpPairsN;

    const int warp_pair_n =
        warp_id % kM21WarpPairsN;

    const int block_row =
        static_cast<int>(blockIdx.y) * kM21BlockM;

    const int block_col =
        static_cast<int>(blockIdx.x) * kM21BlockN;

    const int warp_row =
        warp_m * kWmmaM;

    const int warp_col0 =
        warp_pair_n * (2 * kWmmaN);

    const int warp_col1 =
        warp_col0 + kWmmaN;

    wmma::fragment<
        wmma::accumulator,
        kWmmaM,
        kWmmaN,
        kWmmaK,
        float> c_frag0;

    wmma::fragment<
        wmma::accumulator,
        kWmmaM,
        kWmmaN,
        kWmmaK,
        float> c_frag1;

    wmma::fill_fragment(c_frag0, 0.0f);
    wmma::fill_fragment(c_frag1, 0.0f);

    #pragma unroll 1
    for (int k0 = 0;
         k0 < kM18N;
         k0 += kM21BlockK) {

        // ---- Cooperative A stage: 64x64 ----
        // 4096 half = 512 uint4 vectors: exactly one vector/thread.
        const int a_vec = tid;
        const int a_row = a_vec >> 3;
        const int a_col = (a_vec & 7) << 3;

        const uint4 a4 =
            *reinterpret_cast<const uint4*>(
                &a[
                    (block_row + a_row) * kM18N +
                    k0 +
                    a_col]);

        *reinterpret_cast<uint4*>(
            &a_shared[a_row][a_col]) = a4;

        // ---- Cooperative B stage: 64x128 ----
        // 8192 half = 1024 uint4 vectors: two vectors/thread.
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int b_vec =
                tid + pass * kM21WarpsPerBlock * kWarpSize;

            const int b_row =
                b_vec >> 4;          // /16 vectors per 128-half row

            const int b_col =
                (b_vec & 15) << 3;   // *8 half per uint4

            const uint4 b4 =
                *reinterpret_cast<const uint4*>(
                    &b[
                        (k0 + b_row) * kM18N +
                        block_col +
                        b_col]);

            *reinterpret_cast<uint4*>(
                &b_shared[b_row][b_col]) = b4;
        }

        __syncthreads();

        // Reuse one A fragment for two adjacent B fragments.
        #pragma unroll
        for (int kk = 0;
             kk < kM21BlockK;
             kk += kWmmaK) {

            wmma::fragment<
                wmma::matrix_a,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major> a_frag;

            wmma::fragment<
                wmma::matrix_b,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major> b_frag0;

            wmma::fragment<
                wmma::matrix_b,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major> b_frag1;

            const __half* a_ptr =
                &a_shared[warp_row][kk];

            const __half* b_ptr0 =
                &b_shared[kk][warp_col0];

            const __half* b_ptr1 =
                &b_shared[kk][warp_col1];

            wmma::load_matrix_sync(
                a_frag,
                a_ptr,
                kM21ASharedLd);

            wmma::load_matrix_sync(
                b_frag0,
                b_ptr0,
                kM21BSharedLd);

            wmma::load_matrix_sync(
                b_frag1,
                b_ptr1,
                kM21BSharedLd);

            wmma::mma_sync(
                c_frag0,
                a_frag,
                b_frag0,
                c_frag0);

            wmma::mma_sync(
                c_frag1,
                a_frag,
                b_frag1,
                c_frag1);
        }

        __syncthreads();
    }

    const int row =
        block_row + warp_row;

    const int col0 =
        block_col + warp_col0;

    const int col1 =
        block_col + warp_col1;

    wmma::store_matrix_sync(
        &c[row * kM18N + col0],
        c_frag0,
        kM18N,
        wmma::mem_row_major);

    wmma::store_matrix_sync(
        &c[row * kM18N + col1],
        c_frag1,
        kM18N,
        wmma::mem_row_major);
#else
    (void)a;
    (void)b;
    (void)c;
#endif
}

// -----------------------------------------------------------------------------
// Milestone 22: final Tensor Core tuning experiments.
//
// M21 profiler summary:
//   * high MIO/shared-memory stall pressure
//   * ~84% scheduler cycles with no eligible warp
//   * 128-block grid with a large partial final wave
//   * shared-store bank conflicts remain visible
//
// Two focused candidates are tested while M21 stays untouched:
//
// 1) grid64:
//    64x64 output, 8 warps, pair-2 WMMA per warp, K64 staging.
//    This trades some additional staging per output for a much denser
//    16x16 = 256-block grid and a 3-block/SM target.
//
// 2) quad4:
//    64x128 output, 8 warps, each warp owns a 32x32 output region.
//    Two A and two B fragments are reused to produce four accumulator tiles.
//    This cuts shared WMMA fragment loads per output region relative to M21.
// -----------------------------------------------------------------------------

// ----- M22A: 64x64 grid-balanced pair-2 variant -----
constexpr int kM22Grid64WarpsM = 4;
constexpr int kM22Grid64WarpPairsN = 2;
constexpr int kM22Grid64WarpsPerBlock =
    kM22Grid64WarpsM * kM22Grid64WarpPairsN;  // 8

constexpr int kM22Grid64BlockM =
    kM22Grid64WarpsM * kWmmaM;                // 64

constexpr int kM22Grid64BlockN =
    kM22Grid64WarpPairsN * 2 * kWmmaN;        // 64

constexpr int kM22Grid64BlockK = 64;
constexpr int kM22Grid64SharedLd = 72;

__global__ __launch_bounds__(256, 3)
void matmul_m22_wmma_grid64_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    float* __restrict__ c) {

#if __CUDA_ARCH__ >= 700
    __shared__ __align__(32)
        __half a_shared[
            kM22Grid64BlockM][
            kM22Grid64SharedLd];

    __shared__ __align__(32)
        __half b_shared[
            kM22Grid64BlockK][
            kM22Grid64SharedLd];

    const int tid = threadIdx.x;
    const int warp_id = tid / kWarpSize;

    const int warp_m =
        warp_id / kM22Grid64WarpPairsN;

    const int warp_pair_n =
        warp_id % kM22Grid64WarpPairsN;

    const int block_row =
        static_cast<int>(blockIdx.y) *
        kM22Grid64BlockM;

    const int block_col =
        static_cast<int>(blockIdx.x) *
        kM22Grid64BlockN;

    const int warp_row =
        warp_m * kWmmaM;

    const int warp_col0 =
        warp_pair_n * (2 * kWmmaN);

    const int warp_col1 =
        warp_col0 + kWmmaN;

    wmma::fragment<
        wmma::accumulator,
        kWmmaM,
        kWmmaN,
        kWmmaK,
        float> c_frag0;

    wmma::fragment<
        wmma::accumulator,
        kWmmaM,
        kWmmaN,
        kWmmaK,
        float> c_frag1;

    wmma::fill_fragment(c_frag0, 0.0f);
    wmma::fill_fragment(c_frag1, 0.0f);

    #pragma unroll 1
    for (int k0 = 0;
         k0 < kM18N;
         k0 += kM22Grid64BlockK) {

        // A = 64x64 = 512 uint4 vectors.
        #pragma unroll
        for (int pass = 0;
             pass < 2;
             ++pass) {

            const int vec =
                tid +
                pass *
                kM22Grid64WarpsPerBlock *
                kWarpSize;

            const int row =
                vec >> 3;

            const int col =
                (vec & 7) << 3;

            const uint4 value =
                *reinterpret_cast<
                    const uint4*>(
                    &a[
                        (block_row + row) *
                        kM18N +
                        k0 +
                        col]);

            *reinterpret_cast<uint4*>(
                &a_shared[row][col]) =
                value;
        }

        // B = 64x64 = 512 uint4 vectors.
        #pragma unroll
        for (int pass = 0;
             pass < 2;
             ++pass) {

            const int vec =
                tid +
                pass *
                kM22Grid64WarpsPerBlock *
                kWarpSize;

            const int row =
                vec >> 3;

            const int col =
                (vec & 7) << 3;

            const uint4 value =
                *reinterpret_cast<
                    const uint4*>(
                    &b[
                        (k0 + row) *
                        kM18N +
                        block_col +
                        col]);

            *reinterpret_cast<uint4*>(
                &b_shared[row][col]) =
                value;
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0;
             kk < kM22Grid64BlockK;
             kk += kWmmaK) {

            wmma::fragment<
                wmma::matrix_a,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major>
                a_frag;

            wmma::fragment<
                wmma::matrix_b,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major>
                b_frag0;

            wmma::fragment<
                wmma::matrix_b,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major>
                b_frag1;

            const __half* a_ptr =
                &a_shared[
                    warp_row][kk];

            const __half* b_ptr0 =
                &b_shared[
                    kk][warp_col0];

            const __half* b_ptr1 =
                &b_shared[
                    kk][warp_col1];

            // Interleave fragment loads and MMA rather than issuing
            // three shared-memory fragment loads back-to-back.
            wmma::load_matrix_sync(
                a_frag,
                a_ptr,
                kM22Grid64SharedLd);

            wmma::load_matrix_sync(
                b_frag0,
                b_ptr0,
                kM22Grid64SharedLd);

            wmma::mma_sync(
                c_frag0,
                a_frag,
                b_frag0,
                c_frag0);

            wmma::load_matrix_sync(
                b_frag1,
                b_ptr1,
                kM22Grid64SharedLd);

            wmma::mma_sync(
                c_frag1,
                a_frag,
                b_frag1,
                c_frag1);
        }

        __syncthreads();
    }

    const int row =
        block_row + warp_row;

    const int col0 =
        block_col + warp_col0;

    const int col1 =
        block_col + warp_col1;

    wmma::store_matrix_sync(
        &c[row * kM18N + col0],
        c_frag0,
        kM18N,
        wmma::mem_row_major);

    wmma::store_matrix_sync(
        &c[row * kM18N + col1],
        c_frag1,
        kM18N,
        wmma::mem_row_major);
#else
    (void)a;
    (void)b;
    (void)c;
#endif
}

// ----- M22B: 64x128 quad-4 fragment-reuse variant -----
constexpr int kM22QuadWarpsM = 2;
constexpr int kM22QuadWarpsN = 4;
constexpr int kM22QuadWarpsPerBlock =
    kM22QuadWarpsM *
    kM22QuadWarpsN;                           // 8

constexpr int kM22QuadBlockM =
    kM22QuadWarpsM *
    2 *
    kWmmaM;                                   // 64

constexpr int kM22QuadBlockN =
    kM22QuadWarpsN *
    2 *
    kWmmaN;                                   // 128

constexpr int kM22QuadBlockK = 64;
constexpr int kM22QuadASharedLd = 72;
constexpr int kM22QuadBSharedLd = 136;

__global__ __launch_bounds__(256, 2)
void matmul_m22_wmma_quad4_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    float* __restrict__ c) {

#if __CUDA_ARCH__ >= 700
    __shared__ __align__(32)
        __half a_shared[
            kM22QuadBlockM][
            kM22QuadASharedLd];

    __shared__ __align__(32)
        __half b_shared[
            kM22QuadBlockK][
            kM22QuadBSharedLd];

    const int tid = threadIdx.x;
    const int warp_id =
        tid / kWarpSize;

    const int warp_m =
        warp_id /
        kM22QuadWarpsN;

    const int warp_n =
        warp_id %
        kM22QuadWarpsN;

    const int block_row =
        static_cast<int>(blockIdx.y) *
        kM22QuadBlockM;

    const int block_col =
        static_cast<int>(blockIdx.x) *
        kM22QuadBlockN;

    const int warp_row0 =
        warp_m *
        (2 * kWmmaM);

    const int warp_row1 =
        warp_row0 +
        kWmmaM;

    const int warp_col0 =
        warp_n *
        (2 * kWmmaN);

    const int warp_col1 =
        warp_col0 +
        kWmmaN;

    wmma::fragment<
        wmma::accumulator,
        kWmmaM,
        kWmmaN,
        kWmmaK,
        float> c00;

    wmma::fragment<
        wmma::accumulator,
        kWmmaM,
        kWmmaN,
        kWmmaK,
        float> c01;

    wmma::fragment<
        wmma::accumulator,
        kWmmaM,
        kWmmaN,
        kWmmaK,
        float> c10;

    wmma::fragment<
        wmma::accumulator,
        kWmmaM,
        kWmmaN,
        kWmmaK,
        float> c11;

    wmma::fill_fragment(c00, 0.0f);
    wmma::fill_fragment(c01, 0.0f);
    wmma::fill_fragment(c10, 0.0f);
    wmma::fill_fragment(c11, 0.0f);

    #pragma unroll 1
    for (int k0 = 0;
         k0 < kM18N;
         k0 += kM22QuadBlockK) {

        // A = 64x64 = 512 uint4 vectors.
        #pragma unroll
        for (int pass = 0;
             pass < 2;
             ++pass) {

            const int vec =
                tid +
                pass *
                kM22QuadWarpsPerBlock *
                kWarpSize;

            const int row =
                vec >> 3;

            const int col =
                (vec & 7) << 3;

            const uint4 value =
                *reinterpret_cast<
                    const uint4*>(
                    &a[
                        (block_row + row) *
                        kM18N +
                        k0 +
                        col]);

            *reinterpret_cast<uint4*>(
                &a_shared[row][col]) =
                value;
        }

        // B = 64x128 = 1024 uint4 vectors.
        #pragma unroll
        for (int pass = 0;
             pass < 4;
             ++pass) {

            const int vec =
                tid +
                pass *
                kM22QuadWarpsPerBlock *
                kWarpSize;

            const int row =
                vec >> 4;

            const int col =
                (vec & 15) << 3;

            const uint4 value =
                *reinterpret_cast<
                    const uint4*>(
                    &b[
                        (k0 + row) *
                        kM18N +
                        block_col +
                        col]);

            *reinterpret_cast<uint4*>(
                &b_shared[row][col]) =
                value;
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0;
             kk < kM22QuadBlockK;
             kk += kWmmaK) {

            wmma::fragment<
                wmma::matrix_a,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major>
                a_frag0;

            wmma::fragment<
                wmma::matrix_a,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major>
                a_frag1;

            wmma::fragment<
                wmma::matrix_b,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major>
                b_frag0;

            wmma::fragment<
                wmma::matrix_b,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major>
                b_frag1;

            wmma::load_matrix_sync(
                a_frag0,
                &a_shared[
                    warp_row0][kk],
                kM22QuadASharedLd);

            wmma::load_matrix_sync(
                a_frag1,
                &a_shared[
                    warp_row1][kk],
                kM22QuadASharedLd);

            wmma::load_matrix_sync(
                b_frag0,
                &b_shared[
                    kk][warp_col0],
                kM22QuadBSharedLd);

            // Reuse B0 across two output rows.
            wmma::mma_sync(
                c00,
                a_frag0,
                b_frag0,
                c00);

            wmma::mma_sync(
                c10,
                a_frag1,
                b_frag0,
                c10);

            wmma::load_matrix_sync(
                b_frag1,
                &b_shared[
                    kk][warp_col1],
                kM22QuadBSharedLd);

            // Reuse B1 across two output rows.
            wmma::mma_sync(
                c01,
                a_frag0,
                b_frag1,
                c01);

            wmma::mma_sync(
                c11,
                a_frag1,
                b_frag1,
                c11);
        }

        __syncthreads();
    }

    const int global_row0 =
        block_row + warp_row0;

    const int global_row1 =
        block_row + warp_row1;

    const int global_col0 =
        block_col + warp_col0;

    const int global_col1 =
        block_col + warp_col1;

    wmma::store_matrix_sync(
        &c[
            global_row0 *
            kM18N +
            global_col0],
        c00,
        kM18N,
        wmma::mem_row_major);

    wmma::store_matrix_sync(
        &c[
            global_row0 *
            kM18N +
            global_col1],
        c01,
        kM18N,
        wmma::mem_row_major);

    wmma::store_matrix_sync(
        &c[
            global_row1 *
            kM18N +
            global_col0],
        c10,
        kM18N,
        wmma::mem_row_major);

    wmma::store_matrix_sync(
        &c[
            global_row1 *
            kM18N +
            global_col1],
        c11,
        kM18N,
        wmma::mem_row_major);
#else
    (void)a;
    (void)b;
    (void)c;
#endif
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

}  // namespace

float benchmark_wmma_m18_cuda(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    if (m != kM18N || n != kM18N || k != kM18N) {
        throw std::invalid_argument(
            "M18 WMMA baseline requires M=N=K=1024");
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    if (prop.major < 7) {
        throw std::runtime_error(
            "M18 WMMA baseline requires compute capability 7.0+");
    }

    const dim3 block(kWarpsPerBlock * kWarpSize);  // 256 threads
    const dim3 grid(
        static_cast<unsigned int>(kM18N / kBlockN),
        static_cast<unsigned int>(kM18N / kBlockM));

    return benchmark_kernel(
        [&]() {
            matmul_m18_wmma_baseline_kernel<<<grid, block>>>(
                d_a, d_b, d_c);
        },
        warmup_iterations,
        benchmark_iterations);
}

float benchmark_wmma_m19_shared_cuda(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    if (m != kM18N || n != kM18N || k != kM18N) {
        throw std::invalid_argument(
            "M19 shared WMMA kernel requires M=N=K=1024");
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    if (prop.major < 7) {
        throw std::runtime_error(
            "M19 shared WMMA kernel requires compute capability 7.0+");
    }

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_m19_wmma_shared_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    const dim3 block(kWarpsPerBlock * kWarpSize);
    const dim3 grid(
        static_cast<unsigned int>(kM18N / kBlockN),
        static_cast<unsigned int>(kM18N / kBlockM));

    return benchmark_kernel(
        [&]() {
            matmul_m19_wmma_shared_kernel<<<grid, block>>>(
                d_a, d_b, d_c);
        },
        warmup_iterations,
        benchmark_iterations);
}

float benchmark_wmma_m21_pair2_cuda(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    if (m != kM18N ||
        n != kM18N ||
        k != kM18N) {

        throw std::invalid_argument(
            "M21 paired WMMA kernel requires M=N=K=1024");
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(
        &prop,
        device));

    if (prop.major < 7) {
        throw std::runtime_error(
            "M21 paired WMMA kernel requires compute capability 7.0+");
    }

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_m21_wmma_pair2_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    const dim3 block(
        kM21WarpsPerBlock * kWarpSize);

    const dim3 grid(
        static_cast<unsigned int>(
            kM18N / kM21BlockN),
        static_cast<unsigned int>(
            kM18N / kM21BlockM));

    return benchmark_kernel(
        [&]() {
            matmul_m21_wmma_pair2_kernel
                <<<grid, block>>>(
                    d_a,
                    d_b,
                    d_c);
        },
        warmup_iterations,
        benchmark_iterations);
}

float benchmark_wmma_m22_grid64_cuda(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    if (m != kM18N ||
        n != kM18N ||
        k != kM18N) {

        throw std::invalid_argument(
            "M22 grid64 WMMA requires M=N=K=1024");
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(
        &prop,
        device));

    if (prop.major < 7) {
        throw std::runtime_error(
            "M22 grid64 WMMA requires compute capability 7.0+");
    }

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_m22_wmma_grid64_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    const dim3 block(
        kM22Grid64WarpsPerBlock *
        kWarpSize);

    const dim3 grid(
        static_cast<unsigned int>(
            kM18N /
            kM22Grid64BlockN),
        static_cast<unsigned int>(
            kM18N /
            kM22Grid64BlockM));

    return benchmark_kernel(
        [&]() {
            matmul_m22_wmma_grid64_kernel
                <<<grid, block>>>(
                    d_a,
                    d_b,
                    d_c);
        },
        warmup_iterations,
        benchmark_iterations);
}

float benchmark_wmma_m22_quad4_cuda(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    if (m != kM18N ||
        n != kM18N ||
        k != kM18N) {

        throw std::invalid_argument(
            "M22 quad4 WMMA requires M=N=K=1024");
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(
        &prop,
        device));

    if (prop.major < 7) {
        throw std::runtime_error(
            "M22 quad4 WMMA requires compute capability 7.0+");
    }

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_m22_wmma_quad4_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    const dim3 block(
        kM22QuadWarpsPerBlock *
        kWarpSize);

    const dim3 grid(
        static_cast<unsigned int>(
            kM18N /
            kM22QuadBlockN),
        static_cast<unsigned int>(
            kM18N /
            kM22QuadBlockM));

    return benchmark_kernel(
        [&]() {
            matmul_m22_wmma_quad4_kernel
                <<<grid, block>>>(
                    d_a,
                    d_b,
                    d_c);
        },
        warmup_iterations,
        benchmark_iterations);
}

float benchmark_wmma_final_cuda(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int warmup_iterations,
    int benchmark_iterations) {

    return benchmark_wmma_m22_quad4_cuda(
        d_a,
        d_b,
        d_c,
        m,
        n,
        k,
        warmup_iterations,
        benchmark_iterations);
}
