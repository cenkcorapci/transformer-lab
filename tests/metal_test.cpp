#include "transformer/gpu/metal_context.hpp"
#include "transformer/ops/matmul.hpp"
#include "transformer/ops/softmax.hpp"

#include "tools/cpp/runfiles/runfiles.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>

namespace {

std::string FindMetallib(const char* argv0) {
    using bazel::tools::cpp::runfiles::Runfiles;
    std::string error;
    std::unique_ptr<Runfiles> runfiles(Runfiles::CreateForTest(&error));
    if (!runfiles) {
        runfiles.reset(Runfiles::Create(argv0, &error));
    }
    if (!runfiles) {
        return {};
    }
    // Prefer workspace-relative runfiles path.
    const std::string candidates[] = {
        "transformer_lab/shaders/kernels.metallib",
        "shaders/kernels.metallib",
        "_main/shaders/kernels.metallib",
    };
    for (const auto& c : candidates) {
        const std::string path = runfiles->Rlocation(c);
        if (!path.empty()) {
            return path;
        }
    }
    return {};
}

}  // namespace

TEST(MetalTest, SoftmaxMatchesCpu) {
    tlab::gpu::MetalContext ctx;
    if (!ctx.available()) {
        GTEST_SKIP() << "Metal device unavailable";
    }

    const char* argv0 = "all_tests";
    const std::string metallib = FindMetallib(argv0);
    if (metallib.empty() || !ctx.load_library(metallib)) {
        GTEST_SKIP() << "Metal kernels unavailable (install Xcode MetalToolchain)";
    }

    tlab::Tensor input({2, 4}, {1.f, 2.f, 3.f, 4.f, 0.5f, -1.f, 2.f, 0.f});
    tlab::Tensor cpu = tlab::ops::softmax(input);
    tlab::Tensor gpu = ctx.softmax(input);

    ASSERT_EQ(cpu.numel(), gpu.numel());
    for (std::size_t i = 0; i < cpu.numel(); ++i) {
        EXPECT_NEAR(cpu.at(i), gpu.at(i), 1e-4f) << "index " << i;
    }
}

TEST(MetalTest, MatmulMatchesCpu) {
    tlab::gpu::MetalContext ctx;
    if (!ctx.available()) {
        GTEST_SKIP() << "Metal device unavailable";
    }

    const std::string metallib = FindMetallib("all_tests");
    if (metallib.empty() || !ctx.load_library(metallib)) {
        GTEST_SKIP() << "Metal kernels unavailable (install Xcode MetalToolchain)";
    }

    tlab::Tensor a({2, 3}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    tlab::Tensor b({3, 2}, {1.f, 0.f, 0.f, 1.f, 1.f, 1.f});
    tlab::Tensor cpu = tlab::ops::matmul(a, b);
    tlab::Tensor gpu = ctx.matmul(a, b);

    ASSERT_EQ(cpu.numel(), gpu.numel());
    for (std::size_t i = 0; i < cpu.numel(); ++i) {
        EXPECT_NEAR(cpu.at(i), gpu.at(i), 1e-4f) << "index " << i;
    }
}
