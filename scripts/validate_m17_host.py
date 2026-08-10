#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "src" / "matmul.cu").read_text()

N = 1024
BM, BN, BK = 56, 128, 16
TX, TY, TM, TN = 32, 7, 8, 4
AP = 64

def extract_function(name):
    pos = SRC.index("void " + name + "(")
    start = SRC.rfind("__global__", 0, pos)
    brace = SRC.index("{", pos)

    depth = 0
    for i in range(brace, len(SRC)):
        if SRC[i] == "{":
            depth += 1
        elif SRC[i] == "}":
            depth -= 1
            if depth == 0:
                return SRC[start:i+1]

    raise RuntimeError("Unmatched braces")

def validate_source():
    full = extract_function("matmul_m17_1024_full_kernel")
    u8 = extract_function("matmul_m17_1024_unroll8_kernel")

    checks = {
        "1024 constant": "constexpr int kM17N = 1024;" in SRC,
        "8x19 grid constants":
            "constexpr int kM17GridX = 8;" in SRC and
            "constexpr int kM17GridY = 19;" in SRC,
        "full 4-block launch bound":
            "__launch_bounds__(224, 4)" in full,
        "u8 4-block launch bound":
            "__launch_bounds__(224, 4)" in u8,
        "full has no runtime m/n/k device args":
            re.search(r"\bint\s+[mnk]\b", full) is None,
        "u8 has no runtime m/n/k device args":
            re.search(r"\bint\s+[mnk]\b", u8) is None,
        "outer K loop is compile-time and not fully unrolled":
            "#pragma unroll 1\n    for (int k0 = 0; k0 < kM17N;" in full,
        "full compute loop fully unrolled":
            "#pragma unroll\n        for (int kk = 0;" in full,
        "u8 compute loop uses unroll 8":
            "#pragma unroll 8\n        for (int kk = 0;" in u8,
        "tail A condition present":
            "blockIdx.y < kM17FullBlockRows || tid < 64" in full,
        "tail C condition present":
            "blockIdx.y < kM17FullBlockRows || ty < 2" in full,
    }

    for label, ok in checks.items():
        print(("PASS: " if ok else "FAIL: ") + label)
        if not ok:
            return False

    return True

def stage(A, B, by, bx, k0):
    ta = np.zeros((BK, AP), dtype=np.float32)
    tb = np.zeros((BK, BN), dtype=np.float32)

    block_row = by * BM
    block_col = bx * BN

    for ty in range(TY):
        for tx in range(TX):
            tid = ty * TX + tx

            a_linear = tid << 2
            a_local_row = a_linear >> 4
            a_local_col = a_linear & 15

            vals = np.zeros(4, dtype=np.float32)

            if by < 18 or tid < 64:
                gr = block_row + a_local_row
                gc = k0 + a_local_col
                vals[:] = A[gr, gc:gc+4]

            group = a_local_col >> 2
            physical_row = a_local_row ^ (group * TM)

            ta[a_local_col:a_local_col+4, physical_row] = vals

            for p in range(2):
                idx = tid + p * 224
                lr = idx >> 5
                lc = (idx & 31) << 2

                gr = k0 + lr
                gc = block_col + lc

                tb[lr, lc:lc+4] = B[gr, gc:gc+4]

            if tid < 64:
                idx = 448 + tid
                lr = idx >> 5
                lc = (idx & 31) << 2

                gr = k0 + lr
                gc = block_col + lc

                tb[lr, lc:lc+4] = B[gr, gc:gc+4]

    return ta, tb

def validate_shared_mapping():
    rng = np.random.default_rng(17017)

    A = rng.standard_normal((N, N), dtype=np.float32)
    B = rng.standard_normal((N, N), dtype=np.float32)

    cases = [
        (0, 0, 0),
        (7, 3, 496),
        (17, 7, 1008),
        (18, 0, 0),
        (18, 7, 1008),
    ]

    for by, bx, k0 in cases:
        ta, tb = stage(A, B, by, bx, k0)

        block_row = by * BM
        block_col = bx * BN

        expected_b = B[
            k0:k0+BK,
            block_col:block_col+BN
        ]

        if not np.array_equal(tb, expected_b):
            print(
                "FAIL: B staging mismatch",
                by, bx, k0
            )
            return False

        for ty in range(TY):
            thread_row = ty * TM

            for kk in range(BK):
                read_row = (
                    thread_row ^
                    ((kk >> 2) * TM)
                )

                got = ta[
                    kk,
                    read_row:read_row+TM
                ]

                expected = np.zeros(
                    TM,
                    dtype=np.float32
                )

                for i in range(TM):
                    gr = block_row + thread_row + i

                    if gr < N:
                        expected[i] = A[
                            gr,
                            k0 + kk
                        ]

                if not np.array_equal(got, expected):
                    print(
                        "FAIL: A XOR/read mismatch",
                        by, bx, k0, ty, kk
                    )
                    return False

    print("PASS: A/B shared staging and XOR read mapping")
    return True

def validate_output_coverage():
    hits = np.zeros((N, N), dtype=np.uint8)

    for by in range(19):
        for bx in range(8):
            block_row = by * BM
            block_col = bx * BN

            for ty in range(TY):
                if not (by < 18 or ty < 2):
                    continue

                row0 = block_row + ty * TM

                for tx in range(TX):
                    col = block_col + tx * TN

                    for i in range(TM):
                        for j in range(TN):
                            r = row0 + i
                            c = col + j

                            if not (
                                0 <= r < N and
                                0 <= c < N
                            ):
                                print(
                                    "FAIL: out-of-range store",
                                    r, c
                                )
                                return False

                            hits[r, c] += 1

    if np.any(hits != 1):
        bad = np.argwhere(hits != 1)[0]
        print(
            "FAIL: output coverage",
            tuple(bad),
            int(hits[tuple(bad)])
        )
        return False

    print("PASS: every 1024x1024 output written exactly once")
    return True

def main():
    ok = True
    ok &= validate_source()
    ok &= validate_shared_mapping()
    ok &= validate_output_coverage()

    if not ok:
        print("\nM17 HOST VALIDATION FAILED")
        return 1

    print("\nALL M17 HOST-SIDE VALIDATION TESTS PASSED")
    print(
        "Actual CUDA compilation, ptxas results, and T4 "
        "performance still require Colab."
    )

    return 0

if __name__ == "__main__":
    sys.exit(main())
