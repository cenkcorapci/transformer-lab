#include "transformer/ops/matmul.hpp"

#include "transformer/core/error.hpp"

namespace tlab::ops {

Tensor matmul(const Tensor& a, const Tensor& b) {
    if (a.rank() != 2 || b.rank() != 2) {
        throw Error("matmul expects rank-2 tensors");
    }
    const std::size_t M = a.shape()[0];
    const std::size_t K = a.shape()[1];
    const std::size_t K2 = b.shape()[0];
    const std::size_t N = b.shape()[1];
    if (K != K2) {
        throw Error("matmul inner dimensions mismatch");
    }

    Tensor out({M, N}, a.device());
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (std::size_t k = 0; k < K; ++k) {
                acc += a.at(i * K + k) * b.at(k * N + j);
            }
            out.at(i * N + j) = acc;
        }
    }
    return out;
}

}  // namespace tlab::ops
