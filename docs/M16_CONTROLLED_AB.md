# Controlled M13 vs M16-Unroll8 A/B Test

The normal benchmark suite always launches M13 before M16-unroll8. A fixed
launch order can bias a small performance difference when GPU clocks,
temperature, or shared Colab conditions drift over time.

`matmul_ab_bench` removes that ambiguity:

- benchmarks only M13 and M16-unroll8
- verifies both against the same CPU reference before timing
- preconditions both kernels before measured rounds
- uses 20 warmups and 200 timed iterations per call by default
- runs 10 paired rounds
- alternates order every round
- reports per-round paired deltas, medians, means, and win count

Decision rule used by the program:

- accept unroll8 if it wins at least 70% of rounds AND median paired
  improvement is at least 1%
- keep M13 if unroll8 wins at most one third of rounds AND median regression
  is at least 1%
- otherwise treat them as statistically unresolved/tied

This package changes no GEMM kernel code. It exists only to decide which of
the already-validated kernels is actually faster on the Tesla T4.
