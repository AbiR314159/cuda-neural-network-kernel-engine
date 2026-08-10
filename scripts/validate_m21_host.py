#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "src" / "wmma_matmul.cu").read_text()
BENCH = (ROOT / "src" / "m21_bench.cu").read_text()
CMAKE = (ROOT / "CMakeLists.txt").read_text()

N = 1024
WM = 16
WN = 16
WK = 16
BLOCK_M = 64
BLOCK_N = 128
BLOCK_K = 64
WARPS_M = 4
WARP_PAIRS_N = 4
WARPS = 16
THREADS = 512
A_LD = 72
B_LD = 136

def check(cond, label):
    print(("PASS: " if cond else "FAIL: ") + label)
    return cond

def validate_geometry():
    ok = True

    ok &= check(
        BLOCK_M * (N // BLOCK_M) == N,
        "64-row block tiles exactly cover 1024")

    ok &= check(
        BLOCK_N * (N // BLOCK_N) == N,
        "128-column block tiles exactly cover 1024")

    ok &= check(
        (N // BLOCK_M) * (N // BLOCK_N) == 128,
        "grid contains exactly 128 blocks")

    ok &= check(
        WARPS * 32 == THREADS,
        "16 warps = 512 threads")

    ok &= check(
        WARPS_M * WARP_PAIRS_N == WARPS,
        "warp geometry is 4x4")

    # Every warp computes 2 adjacent 16x16 tiles.
    coverage = np.zeros((BLOCK_M, BLOCK_N), dtype=np.uint8)

    for warp in range(WARPS):
        wm = warp // WARP_PAIRS_N
        wn = warp % WARP_PAIRS_N

        row = wm * WM
        col0 = wn * 2 * WN
        col1 = col0 + WN

        coverage[
            row:row+WM,
            col0:col0+WN
        ] += 1

        coverage[
            row:row+WM,
            col1:col1+WN
        ] += 1

    ok &= check(
        np.all(coverage == 1),
        "each 64x128 output element belongs to exactly one warp/tile")

    return ok

def validate_staging():
    ok = True

    # A: 64x64 half => 4096 half => 512 uint4 vectors.
    a_seen = np.zeros((BLOCK_M, BLOCK_K), dtype=np.uint8)

    for tid in range(THREADS):
        a_vec = tid
        a_row = a_vec >> 3
        a_col = (a_vec & 7) << 3

        if not (0 <= a_row < BLOCK_M and
                0 <= a_col <= BLOCK_K - 8):
            return check(False, "A vector staging bounds")

        a_seen[a_row, a_col:a_col+8] += 1

    ok &= check(
        np.all(a_seen == 1),
        "A 64x64 tile staged exactly once")

    # B: 64x128 half => 8192 half => 1024 uint4 vectors.
    b_seen = np.zeros((BLOCK_K, BLOCK_N), dtype=np.uint8)

    for tid in range(THREADS):
        for p in range(2):
            b_vec = tid + p * THREADS
            b_row = b_vec >> 4
            b_col = (b_vec & 15) << 3

            if not (0 <= b_row < BLOCK_K and
                    0 <= b_col <= BLOCK_N - 8):
                return check(False, "B vector staging bounds")

            b_seen[b_row, b_col:b_col+8] += 1

    ok &= check(
        np.all(b_seen == 1),
        "B 64x128 tile staged exactly once")

    ok &= check(
        A_LD % 8 == 0 and
        B_LD % 8 == 0,
        "WMMA shared leading dimensions are half-compatible multiples of 8")

    # Check 32-byte start alignment for every fragment.
    all_aligned = True

    for warp in range(WARPS):
        wm = warp // WARP_PAIRS_N
        wn = warp % WARP_PAIRS_N
        row = wm * WM
        col0 = wn * 2 * WN
        col1 = col0 + WN

        for kk in range(0, BLOCK_K, WK):
            a_byte = (row * A_LD + kk) * 2
            b0_byte = (kk * B_LD + col0) * 2
            b1_byte = (kk * B_LD + col1) * 2

            all_aligned &= (
                a_byte % 32 == 0 and
                b0_byte % 32 == 0 and
                b1_byte % 32 == 0
            )

    ok &= check(
        all_aligned,
        "all shared WMMA fragment starts are 32-byte aligned")

    return ok

def validate_source():
    checks = [
        (
            "void matmul_m19_wmma_shared_kernel(" in SRC,
            "M19 baseline retained"
        ),
        (
            "__global__ __launch_bounds__(512, 2)" in SRC,
            "M21 two-block launch-bound target"
        ),
        (
            "void matmul_m21_wmma_pair2_kernel(" in SRC,
            "M21 kernel present"
        ),
        (
            "wmma::fragment<\n        wmma::accumulator" in SRC and
            "c_frag0" in SRC and
            "c_frag1" in SRC,
            "two accumulator fragments present"
        ),
        (
            "wmma::load_matrix_sync(\n                a_frag" in SRC,
            "A fragment load present"
        ),
        (
            "wmma::mma_sync(\n                c_frag0" in SRC and
            "wmma::mma_sync(\n                c_frag1" in SRC,
            "two MMAs reuse the staged A fragment"
        ),
        (
            "benchmark_wmma_m21_pair2_cuda" in SRC,
            "M21 wrapper present"
        ),
        (
            "=== M21 CONTROLLED SUMMARY ===" in BENCH,
            "controlled benchmark summary present"
        ),
        (
            "Median M21/M19 speedup:" in BENCH,
            "M21/M19 paired comparison present"
        ),
        (
            "add_executable(matmul_m21_bench" in CMAKE,
            "M21 CMake target present"
        ),
        (
            "CUDA::cublas" in CMAKE,
            "cuBLAS reference linked"
        ),
    ]

    ok = True
    for cond, label in checks:
        ok &= check(cond, label)

    return ok

def main():
    ok = True
    ok &= validate_geometry()
    ok &= validate_staging()
    ok &= validate_source()

    if not ok:
        print("\nM21 HOST VALIDATION FAILED")
        return 1

    print("\nALL M21 HOST-SIDE VALIDATION TESTS PASSED")
    print(
        "Actual CUDA compilation, register count, and T4 performance "
        "still require Colab."
    )

    return 0

if __name__ == "__main__":
    sys.exit(main())
