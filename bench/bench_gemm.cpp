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

void gemm_blocked(const float* A, const float* B, float* C, int M, int N, int K, int KC, int NC) {
    for (int x = 0; x < M * N; ++x) C[x] = 0.f;
    for (int jj = 0; jj < N; jj += NC) {
        int jmax = std::min(jj + NC, N);
        for (int kk = 0; kk < K; kk += KC) {
            int kmax = std::min(kk + KC, K);
            for (int i = 0; i < M; ++i)
                for (int k = kk; k < kmax; ++k) {
                    float a = A[i*K + k];
                    for (int j = jj; j < jmax; ++j) C[i*N + j] += a * B[k*N + j];
                }
        }
    }
}

int main() {
    const int M = 512, N = 512, K = 512;
    Tensor A({M, K}), B({K, N}), Cref({M, N}), C({M, N});

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    for (size_t i = 0; i < A.size; ++i) A.data[i] = d(rng);
    for (size_t i = 0; i < B.size; ++i) B.data[i] = d(rng);

    const double flop = 2.0 * M * N * K;

    auto bench = [&](auto fn) {
        double best = 1e30;
        for (int r = 0; r < 4; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            fn();
            auto t1 = std::chrono::steady_clock::now();
            best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        return best;
    };

    double t_ikj = bench([&] { gemm_ikj(A.data, B.data, Cref.data, M, N, K); });
    std::printf("ikj: %.2f ms, %.2f GFLOPS\n", t_ikj, flop / (t_ikj * 1e6));

    const int kcs[] = {32, 64, 128, 256};
    const int ncs[] = {64, 128, 256, 512};
    for (int kc : kcs) {
        for (int nc : ncs) {
            double t = bench([&] { gemm_blocked(A.data, B.data, C.data, M, N, K, kc, nc); });
            float max_diff = 0.f;
            for (size_t i = 0; i < C.size; ++i)
                max_diff = std::max(max_diff, std::fabs(C.data[i] - Cref.data[i]));
            std::printf("blocked KC=%3d NC=%3d: %.2f ms, %.2f GFLOPS, max diff %g\n",
                        kc, nc, t, flop / (t * 1e6), max_diff);
        }
    }
}