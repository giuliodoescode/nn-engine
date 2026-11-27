#pragma once
#include <cstdlib>
#include <cstddef>
#include <utility>
#include <vector>

struct Tensor {
    std::vector<int> shape;
    float* data = nullptr;
    size_t size = 0;

    explicit Tensor(std::vector<int> s) : shape(std::move(s)) {
        size = 1;
        for (int d : shape) size *= d;
        size_t bytes = ((size * sizeof(float) + 31) / 32) * 32;
        data = static_cast<float*>(std::aligned_alloc(32, bytes));
    }
    ~Tensor() { std::free(data); }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
};
