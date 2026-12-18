#pragma once

#include "transformer/core/tensor.hpp"

namespace tlab::ops {

// LayerNorm over the last dimension. input [rows, cols], weight/bias [cols].
Tensor layer_norm(const Tensor& input, const Tensor& weight, const Tensor& bias,
                  float eps = 1e-5f);

}  // namespace tlab::ops
