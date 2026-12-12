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
