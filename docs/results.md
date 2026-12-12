# Results

## Machine
- MacBook Pro Retina 13" Early 2015 (Intel CPU, AVX2/FMA)
- macOS Monterey, clang 14, CMake 3.31.2

## GEMM benchmark (512x512x512, float32)

| Version | Best time (ms) | GFLOPS | Notes |
|---------|----------------|--------|-------|
| Naive (baseline) | 271.73 | 0.99 | Triple loop, single thread |
