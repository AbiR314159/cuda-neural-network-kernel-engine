# CUDA Neural Network Kernel Engine

A from-scratch CUDA performance-engineering project that evolves matrix multiplication from a naive GPU kernel into a **Tensor Core WMMA implementation**, with correctness checks, controlled benchmarks, and Nsight Compute profiling guiding each optimization.

![Final T4 performance](docs/final_performance.png)

## Final Result

Measured on an NVIDIA Tesla T4 for a `1024 × 1024 × 1024` GEMM using FP16 inputs with FP32 accumulation/output:

| Implementation | Median throughput |
|---|---:|
| M21 paired WMMA | 15.51 TFLOP/s |
| M22 grid64 | 15.78 TFLOP/s |
| **M22 quad4 — final** | **19.75 TFLOP/s** |
| cuBLAS Tensor Core | 30.68 TFLOP/s |

The final handwritten kernel:

- passed the CPU-reference correctness test with `max_abs_error = 0`
- beat M21 in **16/16 controlled rounds**
- delivered a **1.27× median speedup** over M21
- reached **64.79% of cuBLAS Tensor Core throughput** in the same controlled run

> Absolute GPU throughput varies with clocks, thermals, and shared-cloud conditions, so optimization decisions use same-run controlled comparisons.

## Final Kernel Design

The promoted M22 `quad4` kernel uses:

- NVIDIA WMMA / Tensor Cores
- FP16 inputs with FP32 accumulation/output
- `64 × 128` output blocks
- `256` threads / `8` warps per block
- `K=64` shared-memory staging
- four `16 × 16` FP32 accumulator fragments per warp
- a `32 × 32` output region per warp
- reuse of two A fragments and two B fragments across four Tensor Core MMA operations

## Optimization Path

The repository keeps earlier kernels and benchmark artifacts to show the optimization process rather than only the final answer.

```text
Naive global-memory GEMM
        ↓
Shared-memory tiling
        ↓
Register tiling
        ↓
Warp-aligned/coalesced access
        ↓
Shared-memory bank-conflict experiments
        ↓
Occupancy/register-pressure tuning
        ↓
WMMA Tensor Core kernels
        ↓
Profiler-guided fragment reuse
        ↓
M22 quad4 final kernel
```

Key ideas explored along the way include coalescing, arithmetic intensity, shared-memory bank conflicts, register pressure, occupancy, latency hiding, warp-level work assignment, Tensor Core fragments, and profiler-driven bottleneck analysis.

## Profiling-Driven Engineering

Nsight Compute was used throughout the project to identify real bottlenecks instead of optimizing by guesswork. Examples of issues investigated include:

- MIO/shared-memory pipeline pressure
- scheduler eligibility and issue-slot utilization
- shared-memory bank conflicts
- uncoalesced global stores
- register-pressure occupancy cliffs
- fragment reuse and Tensor Core utilization

Several technically “cleaner” kernels were intentionally rejected when controlled benchmarks showed that they did not improve end-to-end throughput.

## Build and Run

Requirements:

- NVIDIA GPU with CUDA support
- CUDA Toolkit
- CMake 3.24+
- C++17 compiler supported by the installed CUDA Toolkit

For the Tesla T4 (`sm_75`):

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75

cmake --build build -j2
bash scripts/run_final.sh
```

The final harness compares the promoted custom kernel against cuBLAS Tensor Core GEMM using alternating execution order.

## Repository Structure

```text
.
├── src/       # CUDA kernels and benchmark implementations
├── include/   # headers
├── scripts/   # build, benchmark, and profiling scripts
├── results/   # measured benchmark/profiling output
├── docs/      # validation notes and final project summary
├── CMakeLists.txt
└── README.md
```

## Validation Notes

Detailed milestone validation is preserved in `docs/`, including the final M22 validation and the concise project summary:

- [`docs/FINAL_PROJECT_SUMMARY.md`](docs/FINAL_PROJECT_SUMMARY.md)
- [`docs/M22_VALIDATION.md`](docs/M22_VALIDATION.md)
- [`docs/ROADMAP.md`](docs/ROADMAP.md)

## What This Project Demonstrates

- CUDA C++ kernel development
- GPU execution and memory hierarchy
- shared-memory and register tiling
- coalesced memory access and bank-conflict analysis
- Tensor Core programming with WMMA
- occupancy/register-pressure tradeoffs
- Nsight Compute profiling
- controlled performance benchmarking against cuBLAS
- correctness-first optimization

## License

MIT License. See [`LICENSE`](LICENSE).
