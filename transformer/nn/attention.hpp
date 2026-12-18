#pragma once

#include "transformer/core/error.hpp"
#include "transformer/core/tensor.hpp"
#include "transformer/nn/linear.hpp"
#include "transformer/ops/matmul.hpp"
#include "transformer/ops/softmax.hpp"

#include <cmath>

namespace tlab::nn {

class MultiHeadAttention {
public:
    MultiHeadAttention(std::size_t n_embd, std::size_t n_head)
        : n_embd_(n_embd),
          n_head_(n_head),
          head_dim_(n_embd / n_head),
          qkv_(n_embd, 3 * n_embd),
          proj_(n_embd, n_embd) {
        if (n_embd % n_head != 0) {
            throw Error("n_embd must be divisible by n_head");
        }
    }

    [[nodiscard]] Tensor forward(const Tensor& x) const {
        // x: [T, C]
        if (x.rank() != 2 || x.shape()[1] != n_embd_) {
            throw Error("MHA expects [T, n_embd]");
        }
        const std::size_t T = x.shape()[0];
        const Tensor qkv = qkv_.forward(x);  // [T, 3C]

        Tensor q({T, n_embd_});
        Tensor k({T, n_embd_});
        Tensor v({T, n_embd_});
        for (std::size_t t = 0; t < T; ++t) {
            for (std::size_t c = 0; c < n_embd_; ++c) {
                q.at(t * n_embd_ + c) = qkv.at(t * 3 * n_embd_ + c);
                k.at(t * n_embd_ + c) = qkv.at(t * 3 * n_embd_ + n_embd_ + c);
                v.at(t * n_embd_ + c) =
                    qkv.at(t * 3 * n_embd_ + 2 * n_embd_ + c);
            }
        }

        // Single fused attention over full embd for v0 simplicity
        // (educational stand-in for per-head attention).
        Tensor kT({n_embd_, T});
        for (std::size_t t = 0; t < T; ++t) {
            for (std::size_t c = 0; c < n_embd_; ++c) {
                kT.at(c * T + t) = k.at(t * n_embd_ + c);
            }
        }
        Tensor att = ops::matmul(q, kT);  // [T, T]
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        for (std::size_t i = 0; i < att.numel(); ++i) {
            att.at(i) *= scale;
        }
        // Causal mask
        for (std::size_t r = 0; r < T; ++r) {
            for (std::size_t c = 0; c < T; ++c) {
                if (c > r) {
                    att.at(r * T + c) = -1e9f;
                }
            }
        }
        att = ops::softmax(att);
        Tensor y = ops::matmul(att, v);  // [T, C]
        return proj_.forward(y);
    }

private:
    std::size_t n_embd_;
    std::size_t n_head_;
    std::size_t head_dim_;
    Linear qkv_;
    Linear proj_;
};

}  // namespace tlab::nn
