#include "transformer/core/tensor.hpp"

#include <gtest/gtest.h>

TEST(TensorTest, ShapeAndNumel) {
    tlab::Tensor t({2, 3, 4});
    EXPECT_EQ(t.rank(), 3u);
    EXPECT_EQ(t.numel(), 24u);
    EXPECT_EQ(t.shape()[0], 2u);
    EXPECT_EQ(t.device(), tlab::Device::CPU);
}

TEST(TensorTest, FillAndAccess) {
    tlab::Tensor t({2, 2});
    t.fill(1.5f);
    EXPECT_FLOAT_EQ(t.at(0), 1.5f);
    EXPECT_FLOAT_EQ(t.at(3), 1.5f);
}

TEST(TensorTest, RejectsEmptyShape) {
    EXPECT_THROW(tlab::Tensor(std::vector<std::size_t>{}), tlab::Error);
}
