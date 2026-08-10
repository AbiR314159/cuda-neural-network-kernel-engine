#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "src" / "wmma_matmul.cu").read_text()
BENCH = (ROOT / "src" / "m19_bench.cu").read_text()
CMAKE = (ROOT / "CMakeLists.txt").read_text()

N = 1024
BLOCK_M = 32
BLOCK_N = 64
BLOCK_K = 64
LD = 72
WMMA = 16
THREADS = 256
GRID_X = 16
GRID_Y = 32


def check(label, ok):
    print(("PASS: " if ok else "FAIL: ") + label)
    return bool(ok)


def source_checks():
    tests = {
        "M19 kernel present": "matmul_m19_wmma_shared_kernel" in SRC,
        "M19 wrapper present": "benchmark_wmma_m19_shared_cuda" in SRC,
        "K64 block tile": "constexpr int kM19BlockK = 64;" in SRC,
        "shared stride 72": "constexpr int kM19SharedLd = 72;" in SRC,
        "A shared tile": "a_shared[kBlockM][kM19SharedLd]" in SRC,
        "B shared tile": "b_shared[kM19BlockK][kM19SharedLd]" in SRC,
        "32-byte shared alignment": SRC.count("__align__(32)") >= 2,
        "four-block launch target": "__launch_bounds__(256, 4)" in SRC,
        "vectorized cooperative loads": SRC.count("reinterpret_cast<const uint4*>") >= 2,
        "block synchronization": SRC.count("__syncthreads()") >= 2,
        "shared WMMA A load": "&a_shared[warp_row][kk]" in SRC,
        "shared WMMA B load": "&b_shared[kk][warp_col]" in SRC,
        "WMMA ldm uses padded stride": SRC.count("kM19SharedLd") >= 5,
        "M19 controlled benchmark": "=== M19 CONTROLLED SUMMARY ===" in BENCH,
        "six execution orders": "{{1, 0, 2}}" in BENCH,
        "M19 CMake target": "add_executable(matmul_m19_bench" in CMAKE,
    }
    return all(check(k, v) for k, v in tests.items())


def launch_coverage():
    hits = np.zeros((N // WMMA, N // WMMA), dtype=np.uint8)
    for by in range(GRID_Y):
        for bx in range(GRID_X):
            for warp in range(8):
                warp_m = warp // 4
                warp_n = warp % 4
                tr = by * 2 + warp_m
                tc = bx * 4 + warp_n
                hits[tr, tc] += 1
    return check("all 4096 output WMMA tiles covered exactly once", np.all(hits == 1))


def vector_stage_coverage():
    # A: exactly one 8-half vector per thread.
    a_hits = np.zeros((BLOCK_M, BLOCK_K), dtype=np.uint8)
    for tid in range(THREADS):
        vec = tid
        row = vec >> 3
        col = (vec & 7) << 3
        a_hits[row, col:col+8] += 1

    # B: exactly two 8-half vectors per thread.
    b_hits = np.zeros((BLOCK_K, BLOCK_N), dtype=np.uint8)
    for tid in range(THREADS):
        for p in range(2):
            vec = tid + p * THREADS
            row = vec >> 3
            col = (vec & 7) << 3
            b_hits[row, col:col+8] += 1

    ok = np.all(a_hits == 1) and np.all(b_hits == 1)
    return check("cooperative vector loads cover A/B shared tiles exactly once", ok)


def alignment_checks():
    # Global uint4 loads require 16-byte alignment. WMMA shared fragment loads
    # require 32-byte-aligned starting pointers and half ldm multiple of 8.
    if LD % 8 != 0:
        return check("WMMA shared leading dimension valid", False)

    for by in range(GRID_Y):
        for bx in range(GRID_X):
            block_row = by * BLOCK_M
            block_col = bx * BLOCK_N
            for k0 in range(0, N, BLOCK_K):
                for tid in (0, 1, 7, 8, 127, 255):
                    a_row = tid >> 3
                    a_col = (tid & 7) << 3
                    a_global_bytes = ((block_row + a_row) * N + k0 + a_col) * 2
                    a_shared_bytes = (a_row * LD + a_col) * 2
                    if a_global_bytes % 16 or a_shared_bytes % 16:
                        return check("all representative uint4 A addresses aligned", False)

                    for p in (0, 1):
                        vec = tid + p * THREADS
                        b_row = vec >> 3
                        b_col = (vec & 7) << 3
                        b_global_bytes = ((k0 + b_row) * N + block_col + b_col) * 2
                        b_shared_bytes = (b_row * LD + b_col) * 2
                        if b_global_bytes % 16 or b_shared_bytes % 16:
                            return check("all representative uint4 B addresses aligned", False)

                for warp in range(8):
                    wm = warp // 4
                    wn = warp % 4
                    for kk in range(0, BLOCK_K, WMMA):
                        a_frag_bytes = (wm * WMMA * LD + kk) * 2
                        b_frag_bytes = (kk * LD + wn * WMMA) * 2
                        if a_frag_bytes % 32 or b_frag_bytes % 32:
                            return check("all WMMA shared fragment starts 32-byte aligned", False)

    print("PASS: shared ldm=72 is a valid half WMMA stride")
    print("PASS: representative global/shared uint4 addresses are 16-byte aligned")
    print("PASS: every WMMA shared fragment start is 32-byte aligned")
    return True


def staging_numeric_checks():
    rng = np.random.default_rng(19019)
    A = rng.integers(-8, 9, size=(N, N), dtype=np.int16).astype(np.float32) / 8.0
    B = rng.integers(-8, 9, size=(N, N), dtype=np.int16).astype(np.float32) / 8.0
    Ah = A.astype(np.float16).astype(np.float32)
    Bh = B.astype(np.float16).astype(np.float32)

    if not np.array_equal(A, Ah) or not np.array_equal(B, Bh):
        return check("test inputs survive FP16 conversion exactly", False)

    # Validate the padded shared-memory staging and four K16 subtiles for
    # representative first/interior/last blocks and K64 stages.
    cases = [
        (0, 0, 0),
        (7, 11, 448),
        (31, 15, 960),
    ]

    for by, bx, k0 in cases:
        sa = np.zeros((BLOCK_M, LD), dtype=np.float32)
        sb = np.zeros((BLOCK_K, LD), dtype=np.float32)
        br = by * BLOCK_M
        bc = bx * BLOCK_N

        sa[:, :BLOCK_K] = Ah[br:br+BLOCK_M, k0:k0+BLOCK_K]
        sb[:, :BLOCK_N] = Bh[k0:k0+BLOCK_K, bc:bc+BLOCK_N]

        for warp in range(8):
            wm = warp // 4
            wn = warp % 4
            wr = wm * WMMA
            wc = wn * WMMA
            chunked = np.zeros((WMMA, WMMA), dtype=np.float32)
            for kk in range(0, BLOCK_K, WMMA):
                chunked += sa[wr:wr+WMMA, kk:kk+WMMA] @ sb[kk:kk+WMMA, wc:wc+WMMA]
            direct = Ah[br+wr:br+wr+WMMA, k0:k0+BLOCK_K] @ Bh[k0:k0+BLOCK_K, bc+wc:bc+wc+WMMA]
            if not np.allclose(chunked, direct, atol=2e-4, rtol=2e-4):
                return check(f"numeric shared K64 decomposition block ({by},{bx}) warp {warp}", False)

    print("PASS: exact FP16-representable validation inputs")
    print("PASS: representative padded-shared K64 decompositions match reference")
    return True


def shared_capacity_check():
    bytes_per_block = (BLOCK_M * LD + BLOCK_K * LD) * 2
    print(f"INFO: M19 static shared footprint model = {bytes_per_block} bytes/block")
    return check("four M19 blocks fit within 64 KiB shared-memory budget", bytes_per_block * 4 <= 64 * 1024)


def main():
    ok = True
    ok &= source_checks()
    ok &= launch_coverage()
    ok &= vector_stage_coverage()
    ok &= alignment_checks()
    ok &= staging_numeric_checks()
    ok &= shared_capacity_check()

    if not ok:
        print("\nM19 HOST VALIDATION FAILED")
        return 1

    print("\nALL M19 HOST-SIDE VALIDATION TESTS PASSED")
    print("Actual CUDA compilation, WMMA execution, register usage, and performance require the Tesla T4.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
