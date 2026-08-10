# Roadmap

## Milestone 1 — Baseline
- [x] CPU matrix multiplication
- [x] Naive CUDA matrix multiplication
- [x] Correctness validation
- [x] CUDA-event timing
- [x] GFLOP/s and speedup reporting
- [x] Nsight Compute profiling script

## Milestone 2 — Shared-memory tiling
- [ ] 16x16 tiled GEMM
- [ ] 32x32 tiled GEMM where hardware permits
- [ ] Compare global-memory traffic and occupancy
- [ ] Explain why tiling improves arithmetic intensity

## Milestone 3 — More serious GEMM optimization
- [ ] Register tiling
- [ ] Vectorized memory operations where appropriate
- [ ] Double buffering / asynchronous copies on supported GPUs
- [ ] Tune block/tile shapes
- [ ] Add cuBLAS baseline
- [ ] Plot performance vs matrix size

## Milestone 4 — Neural-network kernels
- [ ] ReLU
- [ ] Softmax
- [ ] LayerNorm
- [ ] Fused bias + activation
- [ ] Convolution
- [ ] Attention building blocks

## Milestone 5 — Portfolio polish
- [ ] Automated benchmark CSV output
- [ ] Charts
- [ ] Nsight screenshots and analysis
- [ ] GPU architecture notes
- [ ] Reproducible Docker/dev-container setup
- [ ] README demo GIF/video
