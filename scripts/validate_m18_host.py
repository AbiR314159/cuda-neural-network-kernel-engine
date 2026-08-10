#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "src" / "wmma_matmul.cu").read_text()
BENCH = (ROOT / "src" / "m18_bench.cu").read_text()
CMAKE = (ROOT / "CMakeLists.txt").read_text()

N = 1024
WM = WN = WK = 16
WARPS_M = 2
WARPS_N = 4
BLOCK_M = WARPS_M * WM
BLOCK_N = WARPS_N * WN
GRID_X = N // BLOCK_N
GRID_Y = N // BLOCK_M


def check(label, ok):
    print(("PASS: " if ok else "FAIL: ") + label)
    return ok


def source_checks():
    tests = {
        "WMMA header included": "#include <mma.h>" in SRC,
        "FP16 type/header available": ("#include <cuda_fp16.h>" in SRC or "#include \"wmma_matmul.hpp\"" in SRC),
        "16x16x16 fragments":
            "constexpr int kWmmaM = 16;" in SRC and
            "constexpr int kWmmaN = 16;" in SRC and
            "constexpr int kWmmaK = 16;" in SRC,
        "8 warps per block": "constexpr int kWarpsPerBlock = 8;" in SRC,
        "A fragment row-major":
            "wmma::matrix_a" in SRC and "wmma::row_major> a_frag" in SRC,
        "B fragment row-major":
            "wmma::matrix_b" in SRC and "wmma::row_major> b_frag" in SRC,
        "FP32 accumulator":
            "wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float" in SRC,
        "WMMA load calls": SRC.count("wmma::load_matrix_sync") >= 2,
        "WMMA MMA call": "wmma::mma_sync" in SRC,
        "WMMA row-major store":
            "wmma::store_matrix_sync" in SRC and "wmma::mem_row_major" in SRC,
        "exact 1024 specialization": "constexpr int kM18N = 1024;" in SRC,
        "controlled M17/M18 benchmark": "=== M18 CONTROLLED SUMMARY ===" in BENCH,
        "exact-half input generation": "0.125f" in BENCH,
        "M18 CMake target": "add_executable(matmul_m18_bench" in CMAKE,
    }
    return all(check(k, v) for k, v in tests.items())


def alignment_checks():
    # cudaMalloc base pointers are sufficiently aligned. For every tile, offsets
    # must also preserve WMMA's 32-byte pointer alignment requirement.
    for by in range(GRID_Y):
        for bx in range(GRID_X):
            for warp in range(8):
                wm = warp // WARPS_N
                wn = warp % WARPS_N
                row = by * BLOCK_M + wm * WM
                col = bx * BLOCK_N + wn * WN

                if not (0 <= row <= N - WM and 0 <= col <= N - WN):
                    return check("all warp output tiles in bounds", False)

                for k0 in range(0, N, WK):
                    # Half input byte offsets.
                    a_bytes = (row * N + k0) * 2
                    b_bytes = (k0 * N + col) * 2
                    # FP32 output byte offset.
                    c_bytes = (row * N + col) * 4
                    if a_bytes % 32 or b_bytes % 32 or c_bytes % 32:
                        return check("all WMMA pointers 32-byte aligned", False)

    print("PASS: all 4096 warp output tiles are in bounds")
    print("PASS: every A/B/C WMMA tile pointer preserves 32-byte alignment")
    return True


def output_coverage():
    hits = np.zeros((N // WM, N // WN), dtype=np.uint8)

    for by in range(GRID_Y):
        for bx in range(GRID_X):
            for warp in range(8):
                wm = warp // WARPS_N
                wn = warp % WARPS_N
                tile_r = by * WARPS_M + wm
                tile_c = bx * WARPS_N + wn
                hits[tile_r, tile_c] += 1

    ok = np.all(hits == 1)
    return check("all 64x64 WMMA output tiles covered exactly once", bool(ok))


def numeric_tile_checks():
    rng = np.random.default_rng(18018)
    # Multiples of 1/8 are exactly representable in float16.
    A = rng.integers(-8, 9, size=(N, N), dtype=np.int16).astype(np.float32) / 8.0
    B = rng.integers(-8, 9, size=(N, N), dtype=np.int16).astype(np.float32) / 8.0

    Ah = A.astype(np.float16).astype(np.float32)
    Bh = B.astype(np.float16).astype(np.float32)

    if not np.array_equal(A, Ah) or not np.array_equal(B, Bh):
        return check("test inputs survive FP16 conversion exactly", False)

    # Representative first/interior/last warp tiles. A WMMA K-loop is exactly
    # the sum of 64 16-wide products; compare that decomposition to NumPy GEMM.
    tiles = [(0, 0), (16, 64), (496, 512), (1008, 1008)]

    for row, col in tiles:
        chunked = np.zeros((16, 16), dtype=np.float32)
        for k0 in range(0, N, 16):
            chunked += Ah[row:row+16, k0:k0+16] @ Bh[k0:k0+16, col:col+16]
        direct = Ah[row:row+16, :] @ Bh[:, col:col+16]
        if not np.allclose(chunked, direct, atol=2e-4, rtol=2e-4):
            return check(f"numeric K16 decomposition at tile ({row},{col})", False)

    print("PASS: exact FP16-representable test inputs")
    print("PASS: representative K16 WMMA tile decompositions match reference")
    return True


def main():
    ok = True
    ok &= source_checks()
    ok &= alignment_checks()
    ok &= output_coverage()
    ok &= numeric_tile_checks()

    if not ok:
        print("\nM18 HOST VALIDATION FAILED")
        return 1

    print("\nALL M18 HOST-SIDE VALIDATION TESTS PASSED")
    print("Actual WMMA compilation/execution still requires the Tesla T4 in Colab.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
