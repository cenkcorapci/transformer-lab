#pragma once

#include "transformer/core/tensor.hpp"

namespace tlab::ops {

// Softmax over the last dimension. Input shape [rows, cols].
Tensor softmax(const Tensor& input);

}  // namespace tlab::ops
