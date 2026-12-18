#include "transformer/ops/softmax.hpp"

#include "transformer/core/error.hpp"

#include <algorithm>
#include <cmath>

namespace tlab::ops {

Tensor softmax(const Tensor& input) {
    if (input.rank() != 2) {
        throw Error("softmax expects a rank-2 tensor [rows, cols]");
    }
    const std::size_t rows = input.shape()[0];
    const std::size_t cols = input.shape()[1];
    Tensor out(input.shape(), input.device());

    for (std::size_t r = 0; r < rows; ++r) {
        const float* in_row = input.data() + r * cols;
        float* out_row = out.data() + r * cols;

        const float max_val = *std::max_element(in_row, in_row + cols);
        float sum = 0.0f;
        for (std::size_t c = 0; c < cols; ++c) {
            out_row[c] = std::exp(in_row[c] - max_val);
            sum += out_row[c];
        }
        const float inv = 1.0f / sum;
        for (std::size_t c = 0; c < cols; ++c) {
            out_row[c] *= inv;
        }
    }
    return out;
}

}  // namespace tlab::ops
