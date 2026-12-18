#pragma once

#include "transformer/core/tensor.hpp"
#include "transformer/ops/matmul.hpp"

namespace tlab::nn {

class Linear {
public:
    Linear(std::size_t in_features, std::size_t out_features)
        : weight_({in_features, out_features}), bias_({out_features}) {
        weight_.fill(0.02f);
        bias_.fill(0.0f);
    }

    [[nodiscard]] Tensor forward(const Tensor& input) const {
        // input [*, in], weight [in, out] -> [*, out]
        // Support [B, in] by treating as matmul.
        auto out = ops::matmul(input, weight_);
        const std::size_t rows = out.shape()[0];
        const std::size_t cols = out.shape()[1];
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                out.at(r * cols + c) += bias_.at(c);
            }
        }
        return out;
    }

    Tensor& weight() { return weight_; }
    Tensor& bias() { return bias_; }
    [[nodiscard]] const Tensor& weight() const { return weight_; }
    [[nodiscard]] const Tensor& bias() const { return bias_; }

private:
    Tensor weight_;
    Tensor bias_;
};

}  // namespace tlab::nn
