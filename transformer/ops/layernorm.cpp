#include "transformer/ops/layernorm.hpp"

#include "transformer/core/error.hpp"

#include <cmath>

namespace tlab::ops {

Tensor layer_norm(const Tensor& input, const Tensor& weight, const Tensor& bias,
                  float eps) {
    if (input.rank() != 2) {
        throw Error("layer_norm expects rank-2 input");
    }
    const std::size_t rows = input.shape()[0];
    const std::size_t cols = input.shape()[1];
    if (weight.numel() != cols || bias.numel() != cols) {
        throw Error("layer_norm weight/bias size mismatch");
    }

    Tensor out(input.shape(), input.device());
    for (std::size_t r = 0; r < rows; ++r) {
        const float* in_row = input.data() + r * cols;
        float* out_row = out.data() + r * cols;

        float mean = 0.0f;
        for (std::size_t c = 0; c < cols; ++c) {
            mean += in_row[c];
        }
        mean /= static_cast<float>(cols);

        float var = 0.0f;
        for (std::size_t c = 0; c < cols; ++c) {
            const float d = in_row[c] - mean;
            var += d * d;
        }
        var /= static_cast<float>(cols);
        const float inv_std = 1.0f / std::sqrt(var + eps);

        for (std::size_t c = 0; c < cols; ++c) {
            out_row[c] =
                (in_row[c] - mean) * inv_std * weight.at(c) + bias.at(c);
        }
    }
    return out;
}

}  // namespace tlab::ops
