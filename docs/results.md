# Results

## Machine
- MacBook Pro Retina 13" Early 2015 (Intel CPU, AVX2/FMA)
- macOS Monterey, clang 14, CMake 3.31.2

## GEMM benchmark (512x512x512, float32)

| Version | Best time (ms) | GFLOPS | Notes |
|---------|----------------|--------|-------|
| Naive (baseline) | 271.73 | 0.99 | Triple loop, single thread |
| Loop reorder (i-k-j) | 16.71 | 16.07 | Sequential access to B and C in inner loop, ~16x vs naive |
| Cache blocking (KC=32, NC=512) | 11.18 | 24.02 | Block of B in L2; best of 16 (KC, NC) combinations, ~1.5x vs i-k-j |
| Register blocking (AVX2 4x16) | 6.90 | 38.91 | 4x16 tile of C in 8 ymm registers, FMA intrinsics; ~2.4x vs i-k-j, max diff 1.1e-5 |

## Week 2: operators (correctness)

All operators are header-only in `include/ops.h` and tested in `tests/test_ops.cpp`.
Layout is NCHW, no padding. No performance numbers yet: the goal of this week was
correctness, optimization comes later.

| Operator | Notes |
|----------|-------|
| relu | Elementwise |
| add | Elementwise |
| softmax | Row-wise on [N, C], max subtraction for numerical stability |
| maxpool2d | NCHW, no padding, `k` and `stride` arguments |
| conv2d | NCHW, no padding, weights [C_out, C_in, KH, KW], bias [C_out], `stride` argument, 3 tests |
