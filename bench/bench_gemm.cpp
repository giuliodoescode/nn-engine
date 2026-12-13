#include "tensor.h"
#include <chrono>
#include <cstdio>
#include <random>
#include <algorithm> 
#include <cmath>
#include <immintrin.h>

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

// Requires M % 4 == 0 and N % 16 == 0
void gemm_micro4x16(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; i += 4) {
        for (int j = 0; j < N; j += 16) {
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                __m256 b0 = _mm256_loadu_ps(&B[k*N + j]);
                __m256 b1 = _mm256_loadu_ps(&B[k*N + j + 8]);
                __m256 a;
                a = _mm256_broadcast_ss(&A[(i+0)*K + k]);
                c00 = _mm256_fmadd_ps(a, b0, c00);
                c01 = _mm256_fmadd_ps(a, b1, c01);
                a = _mm256_broadcast_ss(&A[(i+1)*K + k]);
                c10 = _mm256_fmadd_ps(a, b0, c10);
                c11 = _mm256_fmadd_ps(a, b1, c11);
                a = _mm256_broadcast_ss(&A[(i+2)*K + k]);
                c20 = _mm256_fmadd_ps(a, b0, c20);
                c21 = _mm256_fmadd_ps(a, b1, c21);
                a = _mm256_broadcast_ss(&A[(i+3)*K + k]);
                c30 = _mm256_fmadd_ps(a, b0, c30);
                c31 = _mm256_fmadd_ps(a, b1, c31);
            }
            _mm256_storeu_ps(&C[(i+0)*N + j], c00);
            _mm256_storeu_ps(&C[(i+0)*N + j + 8], c01);
            _mm256_storeu_ps(&C[(i+1)*N + j], c10);
            _mm256_storeu_ps(&C[(i+1)*N + j + 8], c11);
            _mm256_storeu_ps(&C[(i+2)*N + j], c20);
            _mm256_storeu_ps(&C[(i+2)*N + j + 8], c21);
            _mm256_storeu_ps(&C[(i+3)*N + j], c30);
            _mm256_storeu_ps(&C[(i+3)*N + j + 8], c31);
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

    auto diff_vs_ref = [&]() {
        float m = 0.f;
        for (size_t i = 0; i < C.size; ++i)
            m = std::max(m, std::fabs(C.data[i] - Cref.data[i]));
        return m;
    };

    double t_ikj = bench([&] { gemm_ikj(A.data, B.data, Cref.data, M, N, K); });
    std::printf("ikj:             %.2f ms, %.2f GFLOPS\n", t_ikj, flop / (t_ikj * 1e6));

    double t_blk = bench([&] { gemm_blocked(A.data, B.data, C.data, M, N, K, 32, 512); });
    std::printf("blocked 32x512:  %.2f ms, %.2f GFLOPS, max diff %g\n",
                t_blk, flop / (t_blk * 1e6), diff_vs_ref());

    double t_mic = bench([&] { gemm_micro4x16(A.data, B.data, C.data, M, N, K); });
    std::printf("micro 4x16:      %.2f ms, %.2f GFLOPS, max diff %g\n",
                t_mic, flop / (t_mic * 1e6), diff_vs_ref());
}