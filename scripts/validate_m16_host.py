#!/usr/bin/env python3
"""
Host-side validation for Milestone 16.

This does NOT benchmark CUDA. It validates the indexing/math used by the
56x128, K=16 grid-balanced kernel by emulating its block/thread/shared-memory
mapping on CPU and comparing the result with NumPy matmul.

It also checks that the M16 unroll variants remain wired as intended.
"""

from pathlib import Path
import numpy as np
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

BM, BN, BK, AP = 56, 128, 16, 64
TX, TY, TM, TN = 32, 7, 8, 4

def emulate_k16(A, B):
    m, k = A.shape
    k2, n = B.shape
    assert k == k2
    C = np.zeros((m, n), dtype=np.float32)

    for by in range((m + BM - 1) // BM):
        for bx in range((n + BN - 1) // BN):
            acc = np.zeros((TY, TX, TM, TN), dtype=np.float32)
            block_row = by * BM
            block_col = bx * BN

            for k0 in range(0, k, BK):
                tile_a = np.zeros((BK, AP), dtype=np.float32)
                tile_b = np.zeros((BK, BN), dtype=np.float32)

                # Stage A exactly as the CUDA kernel does.
                for ty in range(TY):
                    for tx in range(TX):
                        tid = ty * TX + tx
                        a_linear = tid << 2
                        a_local_row = a_linear >> 4
                        a_local_col = a_linear & 15
                        gr = block_row + a_local_row
                        gc = k0 + a_local_col

                        vals = np.zeros(4, dtype=np.float32)
                        for q in range(4):
                            if gr < m and gc + q < k:
                                vals[q] = A[gr, gc + q]

                        group = a_local_col >> 2
                        physical_row = a_local_row ^ (group * TM)
                        for q in range(4):
                            tile_a[a_local_col + q, physical_row] = vals[q]

                # Stage B exactly as the CUDA kernel does.
                for ty in range(TY):
                    for tx in range(TX):
                        tid = ty * TX + tx

                        for p in range(2):
                            idx = tid + p * 224
                            lr = idx >> 5
                            lc = (idx & 31) << 2
                            gr = k0 + lr
                            gc = block_col + lc

                            for q in range(4):
                                if gr < k and gc + q < n:
                                    tile_b[lr, lc + q] = B[gr, gc + q]

                        if tid < 64:
                            idx = 448 + tid
                            lr = idx >> 5
                            lc = (idx & 31) << 2
                            gr = k0 + lr
                            gc = block_col + lc

                            for q in range(4):
                                if gr < k and gc + q < n:
                                    tile_b[lr, lc + q] = B[gr, gc + q]

                # Compute.
                for ty in range(TY):
                    thread_row = ty * TM
                    for tx in range(TX):
                        thread_col = tx * TN

                        for kk in range(BK):
                            b4 = tile_b[kk, thread_col:thread_col + 4]
                            a_read_row = thread_row ^ ((kk >> 2) * TM)
                            a8 = tile_a[kk, a_read_row:a_read_row + 8]
                            acc[ty, tx] += a8[:, None] * b4[None, :]

            # Store.
            for ty in range(TY):
                for tx in range(TX):
                    for i in range(TM):
                        r = block_row + ty * TM + i
                        if r >= m:
                            continue
                        for j in range(TN):
                            c = block_col + tx * TN + j
                            if c < n:
                                C[r, c] = acc[ty, tx, i, j]

    return C

def source_checks():
    mat = (ROOT / "src" / "matmul.cu").read_text()
    main = (ROOT / "src" / "main.cu").read_text()
    hdr = (ROOT / "include" / "matmul.hpp").read_text()

    checks = {
        "M13 full-unroll kernel present":
            "void matmul_grid_balanced_k16_kernel(" in mat,
        "M16 unroll8 kernel present":
            "void matmul_grid_balanced_k16_unroll8_kernel(" in mat,
        "M16 unroll4 kernel present":
            "void matmul_grid_balanced_k16_unroll4_kernel(" in mat,
        "unroll8 directive correct":
            "#pragma unroll 8\n        for (int kk = 0; kk < kGBK16BlockK; ++kk)" in mat,
        "unroll4 directive correct":
            "#pragma unroll 4\n        for (int kk = 0; kk < kGBK16BlockK; ++kk)" in mat,
        "unroll8 launch bound remains four-block target":
            bool(re.search(
                r"__global__ __launch_bounds__\(224, 4\)\s*"
                r"void matmul_grid_balanced_k16_unroll8_kernel\(",
                mat)),
        "unroll4 launch bound remains four-block target":
            bool(re.search(
                r"__global__ __launch_bounds__\(224, 4\)\s*"
                r"void matmul_grid_balanced_k16_unroll4_kernel\(",
                mat)),
        "unroll8 wrapper declared":
            "benchmark_matmul_grid_balanced_k16_unroll8_cuda" in hdr,
        "unroll4 wrapper declared":
            "benchmark_matmul_grid_balanced_k16_unroll4_cuda" in hdr,
        "unroll8 benchmark integrated":
            "Grid-balanced K16 unroll8 56x128 (8x4/thread)" in main,
        "unroll4 benchmark integrated":
            "Grid-balanced K16 unroll4 56x128 (8x4/thread)" in main,
    }

    return checks

def main():
    rng = np.random.default_rng(20260809)

    # Includes exact boundaries and deliberately awkward dimensions.
    cases = [
        (1, 1, 1),
        (3, 5, 7),
        (8, 4, 9),
        (55, 15, 127),
        (56, 16, 128),
        (57, 17, 129),
        (13, 31, 21),
        (60, 33, 65),
        (5, 19, 140),
    ]

    failed = False
    print("=== CPU kernel-mapping validation ===")
    for m, k, n in cases:
        A = rng.standard_normal((m, k), dtype=np.float32)
        B = rng.standard_normal((k, n), dtype=np.float32)
        got = emulate_k16(A, B)
        ref = A @ B
        ok = np.allclose(got, ref, rtol=2e-4, atol=2e-4)
        err = float(np.max(np.abs(got - ref)))
        print(f"{m}x{k} * {k}x{n}: {'PASS' if ok else 'FAIL'} "
              f"(max abs error {err:.3e})")
        failed |= not ok

    print("\n=== Source integration validation ===")
    for label, ok in source_checks().items():
        print(f"{'PASS' if ok else 'FAIL'}: {label}")
        failed |= not ok

    if failed:
        print("\nVALIDATION FAILED")
        return 1

    print("\nALL HOST-SIDE VALIDATION TESTS PASSED")
    print("Note: NVIDIA GPU compilation/performance still must be tested on a CUDA GPU.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
