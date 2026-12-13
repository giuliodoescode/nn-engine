#pragma once
#include <cassert>
#include <cmath>
#include "tensor.h"

// ReLU: out[i] = max(0, in[i])
inline void relu(const Tensor& in, Tensor& out) {
    assert(in.size == out.size);
    for (size_t i = 0; i < in.size; ++i) {
        out.data[i] = in.data[i] > 0.0f ? in.data[i] : 0.0f;
    }
}

// Add: out[i] = a[i] + b[i]
inline void add(const Tensor& a, const Tensor& b, Tensor& out) {
    assert(a.size == b.size);
    assert(a.size == out.size);
    for (size_t i = 0; i < a.size; ++i) {
        out.data[i] = a.data[i] + b.data[i];
    }
}

// Softmax su ogni riga di un tensore [N, C]
inline void softmax(const Tensor& in, Tensor& out) {
    assert(in.shape.size() == 2);
    assert(in.size == out.size);
    const int rows = in.shape[0];
    const int cols = in.shape[1];
    for (int r = 0; r < rows; ++r) {
        const float* x = in.data + static_cast<size_t>(r) * cols;
        float* y = out.data + static_cast<size_t>(r) * cols;

        // 1) massimo della riga, per la stabilità numerica
        float max_val = x[0];
        for (int c = 1; c < cols; ++c) {
            if (x[c] > max_val) max_val = x[c];
        }

        // 2) exp(x - max) e somma
        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            y[c] = std::exp(x[c] - max_val);
            sum += y[c];
        }

        // 3) normalizzazione: la riga somma a 1
        for (int c = 0; c < cols; ++c) {
            y[c] /= sum;
        }
    }
}

// MaxPool 2D su tensori NCHW: [N, C, H, W] -> [N, C, OH, OW]
// Nessun padding. OH = (H - k) / stride + 1, OW = (W - k) / stride + 1
inline void maxpool2d(const Tensor& in, Tensor& out, int k, int stride) {
    assert(in.shape.size() == 4 && out.shape.size() == 4);
    const int N = in.shape[0], C = in.shape[1];
    const int H = in.shape[2], W = in.shape[3];
    const int OH = (H - k) / stride + 1;
    const int OW = (W - k) / stride + 1;
    assert(out.shape[0] == N && out.shape[1] == C);
    assert(out.shape[2] == OH && out.shape[3] == OW);

    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    float best = -INFINITY;
                    for (int kh = 0; kh < k; ++kh) {
                        for (int kw = 0; kw < k; ++kw) {
                            const int h = oh * stride + kh;
                            const int w = ow * stride + kw;
                            const float v = in.data[((n * C + c) * H + h) * W + w];
                            if (v > best) best = v;
                        }
                    }
                    out.data[((n * C + c) * OH + oh) * OW + ow] = best;
                }
            }
        }
    }
}

// Conv2D su tensori NCHW, senza padding.
// in:     [N, C_in, H, W]
// weight: [C_out, C_in, KH, KW]
// bias:   [C_out]
// out:    [N, C_out, OH, OW]  con OH = (H - KH) / stride + 1, OW = (W - KW) / stride + 1
inline void conv2d(const Tensor& in, const Tensor& weight, const Tensor& bias,
                   Tensor& out, int stride) {
    assert(in.shape.size() == 4 && weight.shape.size() == 4 && out.shape.size() == 4);
    assert(bias.shape.size() == 1);
    const int N = in.shape[0], C_in = in.shape[1];
    const int H = in.shape[2], W = in.shape[3];
    const int C_out = weight.shape[0];
    const int KH = weight.shape[2], KW = weight.shape[3];
    const int OH = (H - KH) / stride + 1;
    const int OW = (W - KW) / stride + 1;
    assert(weight.shape[1] == C_in);
    assert(bias.shape[0] == C_out);
    assert(out.shape[0] == N && out.shape[1] == C_out);
    assert(out.shape[2] == OH && out.shape[3] == OW);

    for (int n = 0; n < N; ++n) {
        for (int co = 0; co < C_out; ++co) {
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    float acc = bias.data[co];
                    for (int ci = 0; ci < C_in; ++ci) {
                        for (int kh = 0; kh < KH; ++kh) {
                            for (int kw = 0; kw < KW; ++kw) {
                                const int h = oh * stride + kh;
                                const int w = ow * stride + kw;
                                const float x = in.data[((n * C_in + ci) * H + h) * W + w];
                                const float k = weight.data[((co * C_in + ci) * KH + kh) * KW + kw];
                                acc += x * k;
                            }
                        }
                    }
                    out.data[((n * C_out + co) * OH + oh) * OW + ow] = acc;
                }
            }
        }
    }
}

// BatchNorm (inferenza) su tensori NCHW: [N, C, H, W] -> stessa shape
// gamma, beta, mean, var: [C]
// y = gamma * (x - mean) / sqrt(var + eps) + beta
inline void batchnorm(const Tensor& in, const Tensor& gamma, const Tensor& beta,
                      const Tensor& mean, const Tensor& var, Tensor& out,
                      float eps = 1e-5f) {
    assert(in.shape.size() == 4);
    assert(in.size == out.size);
    const int N = in.shape[0], C = in.shape[1];
    const int HW = in.shape[2] * in.shape[3];
    assert(gamma.size == static_cast<size_t>(C) && beta.size == static_cast<size_t>(C));
    assert(mean.size == static_cast<size_t>(C) && var.size == static_cast<size_t>(C));

    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            const float scale = gamma.data[c] / std::sqrt(var.data[c] + eps);
            const float shift = beta.data[c] - mean.data[c] * scale;
            const float* x = in.data + (static_cast<size_t>(n) * C + c) * HW;
            float* y = out.data + (static_cast<size_t>(n) * C + c) * HW;
            for (int i = 0; i < HW; ++i) {
                y[i] = x[i] * scale + shift;
            }
        }
    }
}
