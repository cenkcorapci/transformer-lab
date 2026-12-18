#pragma once

#include "transformer/core/tensor.hpp"

namespace tlab::ops {

// C[M,N] = A[M,K] * B[K,N]
Tensor matmul(const Tensor& a, const Tensor& b);

}  // namespace tlab::ops
