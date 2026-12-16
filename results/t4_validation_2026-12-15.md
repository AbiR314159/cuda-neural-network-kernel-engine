# T4 validation run, December 15, 2026

Abi ran `matmul_final_bench` in Google Colab on a Tesla T4 with CUDA Toolkit 13.0.88, GNU C++ 13.3.0, and NVIDIA driver 580.82.07. The Release build targeted CUDA architecture 75 and compiled and linked successfully. The tested revision was `234cfac11c5ce997c40302399bf90d8406319d3f`.

The workload was a 1024 × 1024 × 1024 GEMM with FP16 inputs and FP32 output. The custom M22 quad4 kernel passed the CPU reference check with maximum absolute error 0 on the benchmark inputs. The host regression test separately covers rejection of non-finite differences.

| Round | First implementation | Custom GFLOP/s | cuBLAS GFLOP/s |
| ---: | --- | ---: | ---: |
| 1 | Custom | 11436.11 | 18307.52 |
| 2 | cuBLAS | 14053.01 | 18290.40 |
| 3 | Custom | 15240.95 | 24043.53 |
| 4 | cuBLAS | 15333.37 | 24054.91 |
| 5 | Custom | 15400.81 | 24385.05 |
| 6 | cuBLAS | 17626.48 | 24381.46 |
| 7 | Custom | 18825.32 | 29240.82 |
| 8 | cuBLAS | 17421.98 | 27922.82 |
| 9 | Custom | 17967.88 | 28696.66 |
| 10 | cuBLAS | 17869.39 | 28727.56 |
| 11 | Custom | 18339.46 | 28751.74 |
| 12 | cuBLAS | 17804.02 | 28409.00 |

The benchmark reported median throughput of 17,524.23 GFLOP/s for the custom kernel and 26,153.93 GFLOP/s for cuBLAS. The median of the 12 paired custom/cuBLAS ratios was 0.63×, with 0 of 12 custom wins. This statistic is calculated from round-by-round ratios.

The historical tuning run in [the earlier results CSV](final_t4_1024_results.csv) recorded 19.75 TFLOP/s for quad4 and 30.68 TFLOP/s for cuBLAS. Both implementations recorded lower absolute throughput in this run. The two sessions were separate, so this comparison alone cannot isolate the cause of that difference.
