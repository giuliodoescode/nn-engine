#include "tensor.h"
#include <chrono>
#include <cstdio>
#include <random>

void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float acc = 0.f;
            for (int k = 0; k < K; ++k) acc += A[i*K + k] * B[k*N + j];
            C[i*N + j] = acc;
        }
}

int main() {
    const int M = 512, N = 512, K = 512;
    Tensor A({M, K}), B({K, N}), C({M, N});

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    for (size_t i = 0; i < A.size; ++i) A.data[i] = d(rng);
    for (size_t i = 0; i < B.size; ++i) B.data[i] = d(rng);

    auto t0 = std::chrono::steady_clock::now();
    gemm_naive(A.data, B.data, C.data, M, N, K);
    auto t1 = std::chrono::steady_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double gflops = 2.0 * M * N * K / (ms * 1e6);
    std::printf("naive: %.2f ms, %.2f GFLOPS\n", ms, gflops);
}
