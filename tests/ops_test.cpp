#include "transformer/ops/matmul.hpp"
#include "transformer/ops/softmax.hpp"

#include <gtest/gtest.h>

#include <cmath>

TEST(OpsTest, MatmulTwoByTwo) {
    tlab::Tensor a({2, 2}, {1.f, 2.f, 3.f, 4.f});
    tlab::Tensor b({2, 2}, {5.f, 6.f, 7.f, 8.f});
    tlab::Tensor c = tlab::ops::matmul(a, b);
    EXPECT_EQ(c.shape()[0], 2u);
    EXPECT_EQ(c.shape()[1], 2u);
    EXPECT_FLOAT_EQ(c.at(0), 19.f);
    EXPECT_FLOAT_EQ(c.at(1), 22.f);
    EXPECT_FLOAT_EQ(c.at(2), 43.f);
    EXPECT_FLOAT_EQ(c.at(3), 50.f);
}

TEST(OpsTest, SoftmaxRowsSumToOne) {
    tlab::Tensor x({2, 3}, {1.f, 2.f, 3.f, 0.f, 0.f, 0.f});
    tlab::Tensor y = tlab::ops::softmax(x);
    for (std::size_t r = 0; r < 2; ++r) {
        float sum = 0.f;
        for (std::size_t c = 0; c < 3; ++c) {
            sum += y.at(r * 3 + c);
        }
        EXPECT_NEAR(sum, 1.0f, 1e-5f);
    }
}
