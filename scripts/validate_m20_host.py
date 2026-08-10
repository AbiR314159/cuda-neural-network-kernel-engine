#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1]

def validate_identity():
    rng = np.random.default_rng(20020)
    for m, n, k in [(1,1,1),(3,5,7),(16,32,8),(31,17,29),(64,64,64)]:
        A = rng.standard_normal((m,k), dtype=np.float32)
        B = rng.standard_normal((k,n), dtype=np.float32)
        direct = A @ B
        via = (B.T @ A.T).T
        if not np.allclose(direct, via, rtol=1e-5, atol=1e-5):
            print('FAIL: row-major transpose identity', m, n, k)
            return False
    print('PASS: cuBLAS row-major transpose identity')
    return True

def validate_sources():
    cs = (ROOT/'src'/'cublas_tensor.cu').read_text()
    bs = (ROOT/'src'/'m20_bench.cu').read_text()
    cm = (ROOT/'CMakeLists.txt').read_text()
    checks = {
        'cublasGemmEx present': 'cublasGemmEx(' in cs,
        'FP16 input datatype': cs.count('CUDA_R_16F') >= 2,
        'FP32 output datatype': 'CUDA_R_32F' in cs,
        'FP32 compute mode': 'CUBLAS_COMPUTE_32F' in cs,
        'cuBLAS default heuristic': 'CUBLAS_GEMM_DEFAULT' in cs,
        'row-major B first operand': 'd_b,\n            CUDA_R_16F,\n            n,' in cs,
        'row-major A second operand': 'd_a,\n            CUDA_R_16F,\n            k,' in cs,
        'cuBLAS correctness gate': 'check_result("cuBLAS Tensor Core"' in bs,
        'controlled summary': '=== M20 CONTROLLED SUMMARY ===' in bs,
        'custom/cuBLAS comparison': 'Median M19/cuBLAS fraction:' in bs,
        'cuBLAS linked': 'target_link_libraries(matmul_m20_bench PRIVATE CUDA::cublas)' in cm,
    }
    ok = True
    for label, passed in checks.items():
        print(('PASS: ' if passed else 'FAIL: ') + label)
        ok &= passed
    return ok

def main():
    ok = validate_identity() and validate_sources()
    if not ok:
        print('\nM20 HOST VALIDATION FAILED')
        return 1
    print('\nALL M20 HOST-SIDE VALIDATION TESTS PASSED')
    print('CUDA compilation and T4 performance still require Colab.')
    return 0

if __name__ == '__main__':
    sys.exit(main())
