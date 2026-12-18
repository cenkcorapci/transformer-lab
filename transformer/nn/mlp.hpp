#pragma once

#include "transformer/core/tensor.hpp"
#include "transformer/nn/linear.hpp"

#include <cmath>

namespace tlab::nn {

class FeedForward {
public:
    explicit FeedForward(std::size_t n_embd)
        : fc_(n_embd, 4 * n_embd), proj_(4 * n_embd, n_embd) {}

    [[nodiscard]] Tensor forward(const Tensor& x) const {
        Tensor h = fc_.forward(x);
        for (std::size_t i = 0; i < h.numel(); ++i) {
            // GELU tanh approximation
            const float v = h.at(i);
            const float u = 0.79788456f * (v + 0.044715f * v * v * v);
            h.at(i) = 0.5f * v * (1.0f + std::tanh(u));
        }
        return proj_.forward(h);
    }

private:
    Linear fc_;
    Linear proj_;
};

}  // namespace tlab::nn
