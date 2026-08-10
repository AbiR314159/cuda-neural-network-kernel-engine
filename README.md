# CUDA Neural Network Kernel Engine

A from-scratch CUDA GEMM optimization project focused on understanding how
high-performance GPU matrix multiplication evolves from a naïve CUDA kernel
into a Tensor Core implementation.

## Final result

On a Tesla T4 for a `1024 x 1024 x 1024` GEMM:

| Kernel | Precision | Median throughput |
|---|---:|---:|
| M21 paired WMMA | FP16 -> FP32 | 15.51 TFLOP/s |
| M22 grid64 | FP16 -> FP32 | 15.78 TFLOP/s |
| **M22 quad4 — final** | **FP16 -> FP32** | **19.75 TFLOP/s** |
| cuBLAS Tensor Core | FP16 -> FP32 | 30.68 TFLOP/s |

The final custom kernel:

- passed the CPU-reference correctness test with `max_abs_error = 0`
- beat M21 in **16/16** controlled rounds
- delivered a **1.27x** median speedup over M21
- reached **64.79% of cuBLAS Tensor Core throughput** in the same controlled run

![Final T4 performance](docs/final_performance.png)

> Absolute throughput varies with GPU clocks, thermals, and shared Colab
> conditions. Same-run controlled comparisons are used for optimization
> decisions.

## Final kernel design

The promoted M22 `quad4` kernel uses:

- NVIDIA WMMA / Tensor Cores
- FP16 inputs with FP32 accumulation/output
- `64 x 128` output blocks
- `256` threads / `8` warps per block
- a `K=64` shared-memory staging tile
- four `16 x 16` FP32 accumulator fragments per warp
- each warp computing a `32 x 32` output region
- reuse of two A fragments and two B fragments across four Tensor Core MMAs

The design was selected after profiling the previous kernel with Nsight Compute,
which showed substantial MIO/shared-memory stalls and low scheduler eligibility.

## Build and run

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75

cmake --build build -j2

bash scripts/run_final.sh
```

The final benchmark compares the promoted custom kernel against cuBLAS Tensor
Core GEMM using alternating execution order.

## Project progression

The repository deliberately keeps earlier kernels and benchmark harnesses 
in order to keep a track of evolution through major stages such as the
naïve CUDA, shared-memory tilting, register tilting, coalescing,
bank-conflicting work, optimization of occupancy/grid tuning,
FP32 specialization, first WMMA, shared-memory WMMA, profiler-guided 
fragment reuse, and the final quad4 Tensor Core kernel.

---

# abi-gpu-kernels

A from-scratch CUDA performance-engineering project focused on understanding how GPU kernels work, how memory behavior affects throughput, and how systematic optimization changes performance.

The project starts with matrix multiplication and grows into neural-network primitives such as activation, normalization, convolution, and attention kernels.

> This repository is an original learning/engineering project. NVIDIA CUDA Samples and official CUDA documentation are used as references for CUDA concepts and profiling practices; their implementations are not copied into this codebase.

## Why this project exists

The goal is not to call a high-level library and claim GPU experience. The goal is to implement kernels, verify them against a CPU reference, benchmark them, profile them, identify bottlenecks, and improve them one optimization at a time.

## Milestone 1

Currently implemented:

- CPU reference matrix multiplication
- Naive CUDA matrix-multiplication kernel
- Deterministic correctness checking
- CUDA-event kernel timing
- GFLOP/s reporting
- CPU-vs-GPU speedup reporting
- Nsight Compute profiling script

## Architecture

```text
Host / CPU
  |
  |  random input generation
  |  CPU reference result
  v
CUDA device memory
  |
  v
naive CUDA GEMM kernel
  |
  v
correctness comparison + benchmark report
```

## Build

Requirements:

- NVIDIA GPU with CUDA support
- CUDA Toolkit
- CMake 3.24+
- C++17 compiler supported by your CUDA Toolkit

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run

```bash
./build/matmul_bench --size 512 --warmup 5 --iterations 20
```

Example output shape:

```text
GPU: <your GPU>
Compute capability: X.Y
Global memory: X.XX GiB

Matrix: 512 x 512 * 512 x 512
CPU time: ... ms
GPU kernel time: ... ms
CPU throughput: ... GFLOP/s
GPU throughput: ... GFLOP/s
Kernel speedup vs CPU: ...x
Correctness: PASS
```

Run a size sweep:

```bash
./scripts/run_benchmarks.sh
```

## Profile with Nsight Compute

```bash
./scripts/profile_naive.sh ./build/matmul_bench 1024
```

The first profiling questions are:

1. How much time does the kernel spend waiting on memory?
2. Are global-memory accesses coalesced?
3. What occupancy is achieved?
4. How much arithmetic work is performed per byte loaded?
5. Why does the naive implementation reread so much matrix data?

Those observations will motivate the next implementation: shared-memory tiled GEMM.

## Planned optimization ladder

```text
CPU reference
   ↓
Naive CUDA GEMM
   ↓
Shared-memory tiled GEMM
   ↓
Register tiling / launch tuning
   ↓
cuBLAS comparison
   ↓
Neural-network kernels
   ↓
Fused / architecture-aware kernels
```

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the full plan.

## Reference material

- NVIDIA CUDA C++ Programming Guide
- NVIDIA CUDA Best Practices Guide
- NVIDIA Nsight Compute documentation
- NVIDIA CUDA Samples


## Milestone 2: Shared-memory tiled GEMM

The second CUDA implementation introduces 16x16 shared-memory tiling and
compares it directly against the naive global-memory kernel.

Initial Tesla T4 result at 512x512:

- Naive CUDA: 257.41 GFLOP/s
- Tiled CUDA: 315.83 GFLOP/s
- Same-run improvement: 1.23x
- Both implementations: correctness PASS

Cloud GPU performance varies between runs, so optimization conclusions are
based on same-run comparisons rather than comparisons across separate sessions.

## Milestone 3: Tile-size sweep

This milestone compares four CUDA GEMM variants on the same input:

- naive global-memory kernel
- 8x8 shared-memory tiles
- 16x16 shared-memory tiles
- 32x32 shared-memory tiles

Each result is checked against the CPU reference before being considered valid.
The benchmark reports same-run speedup relative to the naive CUDA kernel and
selects the fastest implementation for each matrix size.

Run:

```bash
bash scripts/run_milestone3_tile_sweep.sh
```

The complete output is saved to `results/milestone3_tile_sweep.txt`.

## Measured tile-sweep results — Tesla T4

| Matrix | Naive CUDA | Best tiled | Best tile | Same-run speedup |
|---|---:|---:|---:|---:|
| 256x256 | 332.04 GFLOP/s | 394.17 GFLOP/s | 16x16 | 1.19x |
| 512x512 | 390.18 GFLOP/s | 504.42 GFLOP/s | 32x32 | 1.29x |
| 1024x1024 | 396.13 GFLOP/s | 714.84 GFLOP/s | 32x32 | 1.80x |

All tested CUDA variants passed correctness checks against the CPU reference.

An important result from the sweep is that smaller tiles are not automatically
better: the 8x8 tiled implementation was slower than the naive kernel at
256x256 and 512x512. The best tile size also changed with workload size.

## Milestone 4: cuBLAS SGEMM baseline

This milestone adds NVIDIA cuBLAS `cublasSgemm()` as a vendor-optimized FP32
GEMM baseline.

The benchmark reports:

- naive CUDA throughput
- 8x8, 16x16, and 32x32 tiled throughput
- cuBLAS SGEMM throughput
- correctness for every implementation
- best handwritten CUDA kernel
- handwritten-kernel throughput as a percentage of cuBLAS

The row-major input matrices are passed to cuBLAS using the identity
`C^T = B^T A^T`, avoiding explicit transpose copies.

Run:

```bash
bash scripts/run_milestone4_cublas.sh
```

The full output is saved to
`results/milestone4_cublas_comparison.txt`.

## Nsight Compute diagnosis

The 32x32 shared-memory kernel was profiled on a Tesla T4 with Nsight Compute.

Key observations:

- achieved occupancy: ~100%
- active warps per SM: 32
- scheduler "one or more eligible": ~20%
- scheduler "no eligible": ~80%
- average eligible warps per scheduler: ~1.07
- dominant warp stall: MIO throttle
- MIO throttle represented ~67.6% of the average cycles between issued instructions
- L1/TEX throughput was near 90%
- Nsight specifically recommended reducing shared-memory pipeline pressure

This means the next optimization should not focus on increasing occupancy.
Instead, it should increase arithmetic work performed per shared-memory load.

## Milestone 5: Register tiling

The new handwritten kernel uses:

- 16x16 threads per block (256 threads)
- a 64x64 output block
- a 16-element K tile
- 4x4 output values accumulated per thread in registers
- 16 accumulators per thread

For each K step, one thread now loads a small vector of A/B values from shared
memory and reuses them across 16 fused multiply-add operations. This reduces
shared-memory instruction pressure per FLOP compared with the original
one-output-per-thread tiled kernel.

Run:

```bash
bash scripts/run_milestone5_register_tiling.sh
```

Then profile only the new kernel with:

```bash
bash scripts/profile_register_tiled.sh
```

## Register-tiled profiling result

Nsight Compute showed that register tiling improved arithmetic reuse, but two
specific access-pattern problems remained:

- shared-memory loads averaged a 2-way bank conflict
- global stores were poorly coalesced
- MIO-throttle stalls represented roughly three quarters of the cycles between
  issued instructions
- only about one quarter of scheduler cycles had an eligible warp
- achieved occupancy was ~80%, so occupancy alone was not the main issue

## Milestone 6: Warp-aligned memory access

The new kernel keeps 16 output accumulators per thread but changes how threads
map to the output tile:

- physical CUDA block: 32x8 threads
- one warp = one `threadIdx.y` row
- each thread computes 8x2 outputs
- each block computes 64x64 outputs
- A is transposed while staged into shared memory
- A is consumed with two `float4` shared-memory loads
- B is consumed with one `float2` shared-memory load
- output is stored with contiguous `float2` writes across a warp
- global A/B staging uses aligned `float4` loads when possible

This is designed specifically to remove the shared-memory bank conflict and
uncoalesced-store problems reported by Nsight Compute.

Benchmark:

```bash
bash scripts/run_milestone6_warp_coalescing.sh
```

Profile:

```bash
bash scripts/profile_warp_coalesced.sh
```

## Milestone 6 Nsight result

The 32x8 warp-coalesced kernel substantially improved the profiler metrics:

- FP32 roofline utilization increased from about 21% to about 45%
- FMA pipeline utilization increased from about 28% to about 50%
- scheduler issue-slot utilization increased from about 25% to about 33%
- MIO-throttle share fell from about 75% to about 60%
- the previous uncoalesced global-store warning disappeared
- the previous shared-load bank-conflict warning disappeared

However, transposing A during shared-memory staging introduced an average
4-way bank conflict on shared stores.

## Milestone 7: XOR-swizzled shared-memory staging

Milestone 7 keeps the 32x8 warp layout and vectorized compute path from
Milestone 6, but permutes the physical shared-memory row used for A:

```text
physical_row = logical_row XOR ((k / 4) * 8)
```

The permutation separates the four K groups written by neighboring threads
into different shared-memory bank regions while preserving each 8-row compute
group as a contiguous aligned region. This lets the kernel keep its two
`float4` A reads per K step without padding the shared tile.

Benchmark:

```bash
bash scripts/run_milestone7_swizzle.sh
```

Profile:

```bash
bash scripts/profile_swizzled.sh
```

## Milestone 7 Nsight result

The XOR swizzle removed the shared-memory bank-conflict warning and improved
several profiler metrics:

- FP32 roofline utilization: ~45% -> ~49%
- FMA pipeline utilization: ~50% -> ~55%
- issue slots busy: ~33% -> ~36%
- MIO-throttle share: ~60% -> ~53%
- no shared-load/store bank-conflict optimization warning remained

However, register usage increased from 63 to 65 registers/thread. That crossed
a residency threshold on the T4:

- theoretical occupancy: 100% -> 75%
- achieved occupancy: ~81% -> ~66%
- register limit: 3 blocks/SM instead of 4

That explains why the cleaner memory behavior did not translate into a clear
1024x1024 speedup.

## Milestone 8: Register-budgeted swizzle

Milestone 8 keeps the conflict-free XOR-swizzled layout but attempts to recover
the lost residency.

Changes:

- `__launch_bounds__(256, 4)` on the optimized kernel
- removal of the temporary 8-element A register array
- direct accumulation from two `float4` A values and one `float2` B value
- simplified integer indexing in the hot path
- existing vectorized memory accesses and coalesced C stores retained

The primary target is <= 64 registers/thread.

Benchmark:

```bash
bash scripts/run_milestone8_regbudget.sh
```

Profile:

```bash
bash scripts/profile_regbudget.sh
```

Optional compiler register report:

```bash
bash scripts/build_with_register_report.sh
```

## Milestone 8 conclusion

The register-budget experiment succeeded technically:

- register use dropped from 65 to 62 registers/thread
- spill stores: 0 bytes
- spill loads: 0 bytes
- theoretical occupancy returned to 100%
- achieved occupancy returned to about 82%

However, the normal 1024x1024 benchmark still favored the simpler
warp-coalesced kernel. That means occupancy was not the main reason the
swizzled branch failed to improve large-matrix throughput.

The remaining dominant profiler signal was still MIO/shared-memory latency.

## Milestone 9: larger 2D register tile

Milestone 9 returns to the fast warp-oriented structure and increases work per
shared-memory instruction.

Configuration:

- block: 32x8 threads = 256 threads
- thread tile: 8x4 outputs = 32 accumulators
- block tile: 64x128 outputs
- K tile: 8
- A shared reads: two float4 values per K step
- B shared reads: one float4 value per K step
- C stores: coalesced float4
- XOR mapping used only where needed for A staging
- launch bound targets at least three resident blocks/SM

Compared with the 64x64 8x2/thread kernel, each thread performs twice as much
output work while increasing shared-memory load instructions from three to
only three: the B load becomes wider rather than more numerous.

At 1024x1024 the grid contains 128 blocks, which is also a better match for a
three-block-per-SM target on a 40-SM Tesla T4 than a much larger 128x128 block
tile would be.

Benchmark:

```bash
bash scripts/run_milestone9_2d_tile.sh
```

Profile:

```bash
bash scripts/profile_2d_tile.sh
```

Compiler register report:

```bash
bash scripts/build_m9_register_report.sh
```

## Milestone 9 Nsight result

The 64x128, 8x4/thread kernel increased useful compute utilization:

- FP32 roofline utilization: ~53%
- FMA pipeline utilization: ~68.5%
- issue slots busy: ~41.9%
- warp cycles per issued instruction: ~11.3

The remaining profiler issues were:

- ~2.7-way shared-memory bank conflicts during shared stores
- 76 registers/thread
- 75% theoretical occupancy
- ~59% achieved occupancy

## Milestone 10: padded shared-memory A tile

Milestone 10 keeps the 64x128 / 8x4 structure but changes A's physical
shared-memory leading dimension from 64 to 68 floats.

The padded stride:

- shifts consecutive K rows by four shared-memory banks
- keeps each row 16-byte aligned because 68 floats = 272 bytes
- preserves aligned float4 compute loads
- allows the XOR swizzle to be removed
- may reduce address-generation overhead in the hot loop

Benchmark:

```bash
bash scripts/run_milestone10_padded.sh
```

Profile:

```bash
bash scripts/profile_2d_padded.sh
```

Compiler register report:

```bash
bash scripts/build_m10_register_report.sh
```

## Milestone 10 Nsight result

Padding A's shared-memory stride removed the shared-bank-conflict warning.

The padded kernel profile showed:

- FMA utilization: ~69%
- issue slots busy: ~42%
- warp cycles per issued instruction: ~11.2
- registers/thread: 73
- theoretical occupancy: 75%
- achieved occupancy: ~59%
- grid size at 1024x1024: 128 blocks
- T4 resident capacity at three blocks/SM: 120 blocks

The 128-block grid therefore spills just eight blocks into a second execution
wave, which Nsight flags as a major tail-effect opportunity.

## Milestone 11: register-budgeted padded kernel

Milestone 11 keeps the winning 64x128 padded design and targets the 64-register
residency threshold.

Changes:

- `__launch_bounds__(256, 4)`
- shorter temporary live ranges in the inner compute loop
- only one A float4 is live at a time
- padded conflict-free shared-memory layout retained
- 32 output accumulators/thread retained

If ptxas reaches <=64 registers/thread without spills, the T4 can potentially
schedule four blocks/SM. With 40 SMs that gives capacity for 160 blocks, enough
for the entire 128-block 1024x1024 grid in a single wave.

Benchmark:

```bash
bash scripts/run_milestone11_regbudget.sh
```

Profiler:

```bash
bash scripts/profile_m11_regbudget.sh
```

Register report:

```bash
bash scripts/build_m11_register_report.sh
```

## Milestone 11 Nsight result

The register-budgeted 64x128 kernel hit the target exactly:

- registers/thread: 64
- block register limit: 4 blocks/SM
- theoretical occupancy: 100%
- achieved occupancy: ~63%
- grid size at 1024x1024: 128 blocks
- waves per SM: 0.80
- FP32 roofline: ~56%
- FMA utilization: ~70.7%
- issue slots busy: ~44.8%

The previous tail problem disappeared, but the new four-block residency means
the grid itself is now too small to fill the device: 40 SMs * 4 blocks/SM =
160-block capacity, versus only 128 blocks of work.

## Milestone 12: grid-balanced 56x128 tile

Milestone 12 changes geometry rather than reducing registers further.

Configuration:

- 32x7 threads = 224 threads / 7 full warps
- 8x4 outputs/thread
- 56x128 output tile
- K tile = 8
- padded A shared-memory stride = 60 floats
- target = 4 resident blocks/SM

At 1024x1024 the grid is 8 x 19 = 152 blocks, close to the 160-block
single-wave capacity. This aims to improve SM utilization while keeping most
of the arithmetic intensity of the 64x128 kernel.

Benchmark:

```bash
bash scripts/run_milestone12_grid_balance.sh
```

Profile:

```bash
bash scripts/profile_m12_grid_balance.sh
```

Register report:

```bash
bash scripts/build_m12_register_report.sh
```

## Milestone 12 Nsight result

The 56x128 grid-balanced kernel validated the grid-size hypothesis:

- grid size: 152 blocks
- waves/SM: 0.95
- registers/thread: 72
- theoretical occupancy: 87.5%
- achieved occupancy: ~64.3%
- FP32 roofline utilization: ~61%
- compute throughput: ~63.8%
- profiler duration: ~1.23 ms

However, relative to the 64x128 register-budgeted kernel:

- FMA utilization fell to ~66.7%
- issue-slot utilization was ~42.2%
- warp cycles/issued instruction rose to ~12.2
- branch efficiency fell to ~97.6%
- executed instruction count increased

## Milestone 13: K=16 staging depth

Milestone 13 keeps the 56x128 / 224-thread geometry but doubles the K tile
from 8 to 16.

Why K=16 is attractive for this exact block shape:

- A = 56x16 = 896 floats = exactly 224 float4 loads
  - every thread loads exactly one A vector
- B = 16x128 = 2048 floats = 512 float4 loads
  - two complete 224-thread passes
  - final 64 vectors handled by two complete warps
- outer-loop barrier count is cut in half
- grid remains 152 blocks at 1024x1024
- 8x4 output tile is unchanged

The A tile uses a 64-row physical layout with an XOR permutation for the four
K-vector groups. The kernel requests the maximum shared-memory carveout because
the K=16 staging footprint is 12 KiB/block; four blocks therefore require
48 KiB of shared memory.

Benchmark:

```bash
bash scripts/run_milestone13_k16.sh
```

Profiler:

```bash
bash scripts/profile_m13_k16.sh
```

Register report:

```bash
bash scripts/build_m13_register_report.sh
```

## Milestone 13 compiler result

The K=16 kernel improved benchmark performance, but ptxas confirmed the
Nsight local-memory warning was caused by real register spilling:

- registers/thread: 72
- stack frame: 16 bytes
- spill stores: 12 bytes
- spill loads: 20 bytes
- shared memory/block: 12,288 bytes

The K=8 grid-balanced kernel used the same 72 registers/thread with zero
spills, so the extra K=16 staging pressure pushed a small amount of state into
local memory.

## Milestone 14: scalarized accumulators

Milestone 14 keeps the exact Milestone 13 geometry and staging strategy:

- 56x128 block tile
- 224 threads / 7 warps
- 8x4 outputs/thread
- K tile = 16
- 152 blocks at 1024x1024
- max shared-memory carveout

The change is deliberately narrow:

- `float acc[8][4]` is replaced by 32 named scalar accumulators
- the output loop is replaced by explicit row stores
- the compiler no longer needs variable-indexed accumulator addressing

Primary compiler targets:

- <=73 registers/thread
- 0-byte stack frame
- 0-byte spill stores
- 0-byte spill loads

Benchmark:

```bash
bash scripts/run_milestone14_scalar.sh
```

Register report:

```bash
bash scripts/build_m14_register_report.sh
```

Profiler:

```bash
bash scripts/profile_m14_scalar.sh
```

## Milestone 14 compiler result

Scalarizing the 32 accumulators did not remove the spill behavior.

Both the original K=16 kernel and scalarized variant compiled to:

- 72 registers/thread
- 16-byte stack frame
- 12 bytes spill stores
- 20 bytes spill loads
- 12,288 bytes shared memory/block

The scalar variant was also slower at 1024x1024, so it is not the preferred
implementation.

## Milestone 15: occupancy vs register pressure

Milestone 15 returns to the faster original M13 kernel and changes only the
minimum-block launch bound:

```cpp
__launch_bounds__(224, 4)
```

becomes:

```cpp
__launch_bounds__(224, 3)
```

Purpose:

- give ptxas more register freedom
- test whether the 4-block residency target is what caused the spills
- potentially eliminate local-memory spill traffic
- directly measure the tradeoff between fewer resident blocks and faster
  individual blocks

The 56x128 tile, K=16 staging, 152-block grid, XOR shared-memory layout, and
shared-memory carveout are unchanged.

Benchmark:

```bash
bash scripts/run_milestone15_relaxed.sh
```

Compiler report:

```bash
bash scripts/build_m15_register_report.sh
```

Profiler:

```bash
bash scripts/profile_m15_relaxed.sh
```

Do not assume zero spills will be faster: lowering residency from four blocks
per SM to three also changes occupancy and grid-wave behavior. The benchmark
decides which tradeoff wins.

## Milestone 15 compiler result

Relaxing the K=16 kernel from four-block to three-block launch bounds removed
the spills completely:

- M13: 72 registers, 16-byte stack, 12-byte spill stores, 20-byte spill loads
- M15 relaxed: 80 registers, 0-byte stack, 0 spill stores, 0 spill loads

However, M15 was slower at 1024x1024. The project therefore keeps the
four-block residency target even though it causes a tiny spill.

## Milestone 16: K-loop unroll sweep

Milestone 16 tests whether the spill can be reduced without giving up
four-block residency.

The original M13 fully unrolls all 16 K iterations. Two otherwise-identical
variants are added:

- `#pragma unroll 8`
- `#pragma unroll 4`

All three retain:

- 56x128 output tile
- 224-thread block
- 8x4 outputs/thread
- K=16
- `__launch_bounds__(224, 4)`
- 152-block grid at 1024x1024
- same shared-memory layout and carveout

Benchmark:

```bash
bash scripts/run_milestone16_unroll.sh
```

Compiler report:

```bash
bash scripts/build_m16_register_report.sh
```

Only profile the fastest partial-unroll variant if it is competitive.

## Milestone 17: exact-1024 fast path

M13 remains the trusted baseline after the controlled M16 test.

M17 adds two kernels specialized for exactly 1024x1024x1024:

- specialized full-unroll
- specialized unroll-8

Both retain the proven architecture:

- 56x128 output tile
- 224 threads
- 8x4 outputs/thread
- K=16
- 152 blocks
- four-block launch target

Specialization removes runtime M/N/K device arguments, all K checks, all
column checks, and generic scalar fallback code. Only the final 16 rows need
tail handling.

Run the controlled benchmark:

```bash
bash scripts/run_milestone17_controlled.sh
```

A specialized variant is promoted only if it beats M13 in at least two thirds
of rounds and has at least a 1% median paired improvement.

Register report:

```bash
bash scripts/build_m17_register_report.sh
```

Host validation:

```bash
python scripts/validate_m17_host.py
```

## Milestone 18: first Tensor Core / WMMA GEMM

M17 is frozen as the final CUDA-core FP32 kernel. Milestone 18 begins the
Tensor Core phase with a correctness-first WMMA implementation for the exact
1024x1024x1024 benchmark.

M18 uses:

- FP16 A/B inputs
- FP32 accumulation and output
- WMMA 16x16x16 fragments
- one warp per 16x16 output tile
- 8 warps / 256 threads per block
- a 32x64 output block
- a 16x32 grid (512 blocks)
- direct global-memory fragment loads (deliberately simple baseline)

The benchmark uses values that are exact multiples of 1/8, so they are
represented identically in FP32 and FP16. M17 and M18 therefore see the same
mathematical inputs while we compare the FP32 CUDA-core path with the first
Tensor Core path.

Run:

```bash
bash scripts/run_milestone18_wmma.sh
```

Do not profile M18 until correctness and the controlled benchmark pass.



## Milestone 19: shared-memory-staged WMMA

M18 proved the first Tensor Core path correct but its direct global-memory
fragment loads were slower than the final M17 FP32 kernel. M19 adds block-level
reuse before WMMA:

- same FP16 inputs / FP32 accumulation and output
- same 32x64 output block and 8 warps/block
- K processed in 64-wide block tiles
- cooperative vectorized global-to-shared staging
- A shared tile: 32x64
- B shared tile: 64x64
- shared leading dimension 72 half values (8-half skew)
- four 16x16x16 WMMA operations per shared-memory stage
- four-block launch target

This reduces duplicated block input traffic and amortizes synchronization over
four Tensor Core MMA steps.

Run:

```bash
bash scripts/run_milestone19_shared_wmma.sh
```

Then, only after correctness/performance are known:

```bash
bash scripts/build_m19_register_report.sh
bash scripts/profile_m19_shared_wmma.sh
```

## Milestone 20: cuBLAS Tensor Core reference

M20 keeps the M19 custom kernel unchanged and adds a cuBLAS mixed-precision
reference using FP16 A/B, FP32 compute, FP32 output, and `cublasGemmEx`.

Run:

```bash
bash scripts/run_milestone20_tensor_reference.sh
```

Profile M19:

```bash
bash scripts/profile_m20_m19_shared.sh
```

## Milestone 21: paired-output WMMA tuning

M21 is the final custom Tensor Core tuning experiment.

The M19 Nsight profile is dominated by MIO/shared-memory stalls. M21 reduces
fragment/staging pressure by giving each warp two adjacent 16x16 output tiles:

- 64x128 output block
- 16 warps / 512 threads
- two accumulator fragments per warp
- one A fragment reused across two B fragments
- K tile remains 64
- exact 8x16 grid = 128 blocks
- cuBLAS Tensor Core remains the reference

Run:

```bash
bash scripts/run_milestone21_pair2.sh
```

Register report:

```bash
bash scripts/build_m21_register_report.sh
```

Profile M21 only after it wins the controlled benchmark:

```bash
bash scripts/profile_m21_pair2.sh
```

## Milestone 22: final Tensor Core tuning

M22 is the final planned kernel-tuning milestone.

The M21 Nsight profile showed that the custom WMMA kernel is still dominated
by MIO/shared-memory latency and also has an inefficient partial final wave.

M22 keeps M21 unchanged and tests two focused alternatives:

- `grid64`: 64x64 output blocks, 8 warps, pair-2 WMMA reuse, 256 blocks
- `quad4`: 64x128 output blocks, 8 warps, each warp computes a 32x32 output
  region using four accumulator fragments

The controlled benchmark compares both variants against M21 and cuBLAS Tensor
Core over 16 balanced-order rounds.

Run:

```bash
bash scripts/run_milestone22_final_tuning.sh
```

The benchmark promotes an M22 variant only if it wins at least 75% of rounds
against M21 and has at least a 2% median paired advantage.
