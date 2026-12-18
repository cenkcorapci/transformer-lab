#pragma once

#include "transformer/core/error.hpp"
#include "transformer/core/tensor.hpp"
#include "transformer/nn/block.hpp"
#include "transformer/nn/linear.hpp"
#include "transformer/ops/layernorm.hpp"

#include <memory>
#include <vector>

namespace tlab::nn {

struct GPTConfig {
    std::size_t vocab_size = 256;
    std::size_t block_size = 32;
    std::size_t n_embd = 32;
    std::size_t n_head = 4;
    std::size_t n_layer = 2;
};

class GPTModel {
public:
    explicit GPTModel(GPTConfig config) : config_(config) {
        // Token embedding as [vocab, n_embd] table stored row-major.
        token_embed_ = Tensor({config_.vocab_size, config_.n_embd});
        token_embed_.fill(0.02f);
        pos_embed_ = Tensor({config_.block_size, config_.n_embd});
        pos_embed_.fill(0.01f);
        for (std::size_t i = 0; i < config_.n_layer; ++i) {
            blocks_.push_back(
                std::make_unique<TransformerBlock>(config_.n_embd, config_.n_head));
        }
        ln_f_w_ = Tensor({config_.n_embd});
        ln_f_b_ = Tensor({config_.n_embd});
        ln_f_w_.fill(1.0f);
        ln_f_b_.fill(0.0f);
        lm_head_ = std::make_unique<Linear>(config_.n_embd, config_.vocab_size);
    }

    [[nodiscard]] const GPTConfig& config() const { return config_; }

    // idx: [T] token ids stored as floats for Tensor uniformity in v0.
    [[nodiscard]] Tensor forward(const Tensor& idx) const {
        if (idx.rank() != 1) {
            throw Error("GPTModel::forward expects rank-1 token ids");
        }
        const std::size_t T = idx.shape()[0];
        if (T > config_.block_size) {
            throw Error("sequence longer than block_size");
        }

        Tensor x({T, config_.n_embd});
        for (std::size_t t = 0; t < T; ++t) {
            const auto id = static_cast<std::size_t>(idx.at(t));
            if (id >= config_.vocab_size) {
                throw Error("token id out of range");
            }
            for (std::size_t c = 0; c < config_.n_embd; ++c) {
                x.at(t * config_.n_embd + c) =
                    token_embed_.at(id * config_.n_embd + c) +
                    pos_embed_.at(t * config_.n_embd + c);
            }
        }

        for (const auto& block : blocks_) {
            x = block->forward(x);
        }
        x = ops::layer_norm(x, ln_f_w_, ln_f_b_);
        return lm_head_->forward(x);  // [T, vocab]
    }

private:
    GPTConfig config_;
    Tensor token_embed_;
    Tensor pos_embed_;
    std::vector<std::unique_ptr<TransformerBlock>> blocks_;
    Tensor ln_f_w_;
    Tensor ln_f_b_;
    std::unique_ptr<Linear> lm_head_;
};

}  // namespace tlab::nn
