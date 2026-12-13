#include "tensor.h"
#include <chrono>
#include <cstdio>
#include <random>
#include <algorithm> 
#include <cmath>

void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float acc = 0.f;
            for (int k = 0; k < K; ++k) acc += A[i*K + k] * B[k*N + j];
            C[i*N + j] = acc;
        }
}

void gemm_ikj(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int x = 0; x < M * N; ++x) C[x] = 0.f;
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k) {
            float a = A[i*K + k];
            for (int j = 0; j < N; ++j) C[i*N + j] += a * B[k*N + j];
        }
}

int main() {
    const int M = 512, N = 512, K = 512;
    Tensor A({M, K}), B({K, N}), C1({M, N}), C2({M, N});

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    for (size_t i = 0; i < A.size; ++i) A.data[i] = d(rng);
    for (size_t i = 0; i < B.size; ++i) B.data[i] = d(rng);

    double best_naive = 1e30, best_ikj = 1e30;

    for (int r = 0; r < 4; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        gemm_naive(A.data, B.data, C1.data, M, N, K);
        auto t1 = std::chrono::steady_clock::now();
        best_naive = std::min(best_naive, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    for (int r = 0; r < 4; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        gemm_ikj(A.data, B.data, C2.data, M, N, K);
        auto t1 = std::chrono::steady_clock::now();
        best_ikj = std::min(best_ikj, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    float max_diff = 0.f;
    for (size_t i = 0; i < C1.size; ++i)
        max_diff = std::max(max_diff, std::fabs(C1.data[i] - C2.data[i]));

    double flop = 2.0 * M * N * K;
    std::printf("naive: %.2f ms, %.2f GFLOPS\n", best_naive, flop / (best_naive * 1e6));
    std::printf("ikj:   %.2f ms, %.2f GFLOPS\n", best_ikj, flop / (best_ikj * 1e6));
    std::printf("max diff naive vs ikj: %g\n", max_diff);
}