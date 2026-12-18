#pragma once

#include "transformer/core/tensor.hpp"
#include "transformer/nn/attention.hpp"
#include "transformer/nn/mlp.hpp"
#include "transformer/ops/layernorm.hpp"

namespace tlab::nn {

class TransformerBlock {
public:
    TransformerBlock(std::size_t n_embd, std::size_t n_head)
        : ln1_w_({n_embd}),
          ln1_b_({n_embd}),
          ln2_w_({n_embd}),
          ln2_b_({n_embd}),
          attn_(n_embd, n_head),
          mlp_(n_embd) {
        ln1_w_.fill(1.0f);
        ln1_b_.fill(0.0f);
        ln2_w_.fill(1.0f);
        ln2_b_.fill(0.0f);
    }

    [[nodiscard]] Tensor forward(const Tensor& x) const {
        Tensor a = ops::layer_norm(x, ln1_w_, ln1_b_);
        a = attn_.forward(a);
        Tensor h(x.shape());
        for (std::size_t i = 0; i < x.numel(); ++i) {
            h.at(i) = x.at(i) + a.at(i);
        }
        Tensor m = ops::layer_norm(h, ln2_w_, ln2_b_);
        m = mlp_.forward(m);
        Tensor out(x.shape());
        for (std::size_t i = 0; i < x.numel(); ++i) {
            out.at(i) = h.at(i) + m.at(i);
        }
        return out;
    }

private:
    Tensor ln1_w_;
    Tensor ln1_b_;
    Tensor ln2_w_;
    Tensor ln2_b_;
    MultiHeadAttention attn_;
    FeedForward mlp_;
};

}  // namespace tlab::nn
