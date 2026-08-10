#!/usr/bin/env python3

from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parents[1]

def check(cond, label):
    print(("PASS: " if cond else "FAIL: ") + label)
    return cond

def main():
    src = (ROOT / "src" / "wmma_matmul.cu").read_text()
    hdr = (ROOT / "include" / "wmma_matmul.hpp").read_text()
    cmake = (ROOT / "CMakeLists.txt").read_text()
    readme = (ROOT / "README.md").read_text()

    ok = True

    checks = [
        ("matmul_m22_wmma_quad4_kernel" in src,
         "final M22 quad4 kernel retained"),
        ("benchmark_wmma_final_cuda" in src,
         "final wrapper implemented"),
        ("benchmark_wmma_final_cuda" in hdr,
         "final wrapper declared"),
        ("benchmark_wmma_m22_quad4_cuda(" in src,
         "final wrapper target retained"),
        ("add_executable(matmul_final_bench" in cmake,
         "final benchmark target in CMake"),
        ("64.79%" in readme,
         "final controlled cuBLAS fraction documented"),
        ("19.75 TFLOP/s" in readme,
         "final controlled throughput documented"),
        ((ROOT / "docs" / "final_performance.png").exists(),
         "final performance chart exists"),
        ((ROOT / "results" / "final_t4_1024_results.csv").exists(),
         "machine-readable final results exist"),
        ((ROOT / "scripts" / "run_final.sh").exists(),
         "one-command final benchmark script exists"),
    ]

    for cond, label in checks:
        ok &= check(cond, label)

    # Verify persisted numeric results.
    csv_path = ROOT / "results" / "final_t4_1024_results.csv"
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))

    lookup = {
        row["kernel"]: float(row["median_gflops"])
        for row in rows
    }

    ok &= check(
        abs(lookup["M22 quad4 (FINAL)"] - 19750.95) < 1e-6,
        "final quad4 median persisted exactly"
    )

    ok &= check(
        abs(lookup["cuBLAS Tensor Core"] - 30676.16) < 1e-6,
        "final cuBLAS median persisted exactly"
    )

    if not ok:
        print("\nFINAL HOST VALIDATION FAILED")
        return 1

    print("\nALL FINAL HOST-SIDE VALIDATION TESTS PASSED")
    print(
        "The final M22 quad4 CUDA kernel itself was hardware-validated "
        "by the user's Tesla T4 run; the newly added final alias/benchmark "
        "still requires a normal CUDA build to confirm integration."
    )
    return 0

if __name__ == "__main__":
    sys.exit(main())
