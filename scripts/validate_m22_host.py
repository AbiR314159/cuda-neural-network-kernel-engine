#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "src" / "wmma_matmul.cu").read_text()
BENCH = (ROOT / "src" / "m22_bench.cu").read_text()
CMAKE = (ROOT / "CMakeLists.txt").read_text()

N = 1024
WM = 16
WN = 16
WK = 16

def check(cond, label):
    print(
        ("PASS: " if cond else "FAIL: ") +
        label)
    return cond

def validate_grid64():
    ok = True

    block_m = 64
    block_n = 64
    block_k = 64
    warps_m = 4
    warp_pairs_n = 2
    warps = 8
    threads = 256
    ld = 72

    ok &= check(
        (N // block_m) *
        (N // block_n) == 256,
        "grid64 uses exactly 256 blocks")

    ok &= check(
        warps * 32 == threads,
        "grid64 uses 8 warps / 256 threads")

    coverage = np.zeros(
        (block_m, block_n),
        dtype=np.uint8)

    for warp in range(warps):
        wm = warp // warp_pairs_n
        wn = warp % warp_pairs_n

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
        "grid64 output tile covered exactly once")

    # Cooperative A/B staging.
    for label in ["A", "B"]:
        seen = np.zeros(
            (64, 64),
            dtype=np.uint8)

        for tid in range(threads):
            for p in range(2):
                vec = tid + p * threads
                row = vec >> 3
                col = (vec & 7) << 3
                seen[
                    row,
                    col:col+8
                ] += 1

        ok &= check(
            np.all(seen == 1),
            f"grid64 {label} tile staged exactly once")

    aligned = True
    for warp in range(warps):
        wm = warp // warp_pairs_n
        wn = warp % warp_pairs_n

        row = wm * WM
        col0 = wn * 2 * WN
        col1 = col0 + WN

        for kk in range(
            0,
            block_k,
            WK):

            addresses = [
                (row * ld + kk) * 2,
                (kk * ld + col0) * 2,
                (kk * ld + col1) * 2,
            ]

            aligned &= all(
                x % 32 == 0
                for x in addresses)

    ok &= check(
        aligned,
        "grid64 WMMA fragment starts are 32-byte aligned")

    return ok

def validate_quad4():
    ok = True

    block_m = 64
    block_n = 128
    block_k = 64
    warps_m = 2
    warps_n = 4
    warps = 8
    threads = 256
    a_ld = 72
    b_ld = 136

    ok &= check(
        (N // block_m) *
        (N // block_n) == 128,
        "quad4 uses exactly 128 blocks")

    ok &= check(
        warps * 32 == threads,
        "quad4 uses 8 warps / 256 threads")

    coverage = np.zeros(
        (block_m, block_n),
        dtype=np.uint8)

    for warp in range(warps):
        wm = warp // warps_n
        wn = warp % warps_n

        row0 = wm * 2 * WM
        row1 = row0 + WM
        col0 = wn * 2 * WN
        col1 = col0 + WN

        for r in [row0, row1]:
            for c in [col0, col1]:
                coverage[
                    r:r+WM,
                    c:c+WN
                ] += 1

    ok &= check(
        np.all(coverage == 1),
        "quad4 output tile covered exactly once")

    a_seen = np.zeros(
        (64, 64),
        dtype=np.uint8)

    for tid in range(threads):
        for p in range(2):
            vec = tid + p * threads
            row = vec >> 3
            col = (vec & 7) << 3
            a_seen[
                row,
                col:col+8
            ] += 1

    ok &= check(
        np.all(a_seen == 1),
        "quad4 A tile staged exactly once")

    b_seen = np.zeros(
        (64, 128),
        dtype=np.uint8)

    for tid in range(threads):
        for p in range(4):
            vec = tid + p * threads
            row = vec >> 4
            col = (vec & 15) << 3
            b_seen[
                row,
                col:col+8
            ] += 1

    ok &= check(
        np.all(b_seen == 1),
        "quad4 B tile staged exactly once")

    aligned = True

    for warp in range(warps):
        wm = warp // warps_n
        wn = warp % warps_n

        row0 = wm * 2 * WM
        row1 = row0 + WM
        col0 = wn * 2 * WN
        col1 = col0 + WN

        for kk in range(
            0,
            block_k,
            WK):

            addresses = [
                (row0 * a_ld + kk) * 2,
                (row1 * a_ld + kk) * 2,
                (kk * b_ld + col0) * 2,
                (kk * b_ld + col1) * 2,
            ]

            aligned &= all(
                x % 32 == 0
                for x in addresses)

    ok &= check(
        aligned,
        "quad4 WMMA fragment starts are 32-byte aligned")

    return ok

def validate_source():
    checks = [
        (
            "void matmul_m21_wmma_pair2_kernel(" in SRC,
            "M21 baseline retained"
        ),
        (
            "__global__ __launch_bounds__(256, 3)\nvoid matmul_m22_wmma_grid64_kernel(" in SRC,
            "grid64 3-block launch target present"
        ),
        (
            "__global__ __launch_bounds__(256, 2)\nvoid matmul_m22_wmma_quad4_kernel(" in SRC,
            "quad4 2-block launch target present"
        ),
        (
            "benchmark_wmma_m22_grid64_cuda" in SRC,
            "grid64 wrapper present"
        ),
        (
            "benchmark_wmma_m22_quad4_cuda" in SRC,
            "quad4 wrapper present"
        ),
        (
            "c00" in SRC and
            "c01" in SRC and
            "c10" in SRC and
            "c11" in SRC,
            "quad4 has four accumulator fragments"
        ),
        (
            "=== M22 FINAL TUNING SUMMARY ===" in BENCH,
            "final tuning summary present"
        ),
        (
            "grid64 wins vs M21:" in BENCH and
            "quad4 wins vs M21:" in BENCH,
            "controlled winner counts present"
        ),
        (
            "add_executable(matmul_m22_bench" in CMAKE,
            "M22 CMake target present"
        ),
        (
            "CUDA::cublas" in CMAKE,
            "cuBLAS reference linked"
        ),
    ]

    ok = True

    for cond, label in checks:
        ok &= check(
            cond,
            label)

    return ok

def main():
    ok = True
    ok &= validate_grid64()
    ok &= validate_quad4()
    ok &= validate_source()

    if not ok:
        print(
            "\nM22 HOST VALIDATION FAILED")
        return 1

    print(
        "\nALL M22 HOST-SIDE VALIDATION TESTS PASSED")

    print(
        "CUDA compilation, ptxas resource usage, and T4 performance "
        "still require Colab.")

    return 0

if __name__ == "__main__":
    sys.exit(main())
