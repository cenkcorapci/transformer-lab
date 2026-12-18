#include "transformer/data/tokenizer.hpp"
#include "transformer/nn/gpt.hpp"

#include <gtest/gtest.h>

TEST(GptTest, ForwardShape) {
    tlab::nn::GPTConfig cfg;
    cfg.vocab_size = 256;
    cfg.block_size = 16;
    cfg.n_embd = 16;
    cfg.n_head = 4;
    cfg.n_layer = 1;

    tlab::nn::GPTModel model(cfg);
    tlab::Tensor idx({4}, {1.f, 2.f, 3.f, 4.f});
    tlab::Tensor logits = model.forward(idx);
    EXPECT_EQ(logits.shape()[0], 4u);
    EXPECT_EQ(logits.shape()[1], 256u);
}

TEST(TokenizerTest, RoundTrip) {
    tlab::data::ByteTokenizer tok;
    const std::string text = "Hi";
    auto ids = tok.encode(text);
    EXPECT_EQ(ids.size(), 2u);
    EXPECT_EQ(tok.decode(ids), text);
}
