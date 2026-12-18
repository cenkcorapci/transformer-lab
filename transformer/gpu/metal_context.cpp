#include "transformer/gpu/metal_context.hpp"

#include "transformer/core/error.hpp"
#include "transformer/gpu/metal_backend.h"

#include <vector>

namespace tlab::gpu {

struct MetalContext::Impl {
    TlabMetalContext* ctx = nullptr;
};

MetalContext::MetalContext() : impl_(std::make_unique<Impl>()) {
    impl_->ctx = tlab_metal_create();
}

MetalContext::~MetalContext() {
    if (impl_ && impl_->ctx) {
        tlab_metal_destroy(impl_->ctx);
        impl_->ctx = nullptr;
    }
}

bool MetalContext::available() const {
    return impl_ && tlab_metal_available(impl_->ctx);
}

std::string MetalContext::device_name() const {
    char buf[256];
    tlab_metal_device_name(impl_ ? impl_->ctx : nullptr, buf, sizeof(buf));
    return std::string(buf);
}

bool MetalContext::load_library(const std::string& metallib_path) {
    if (!impl_ || !impl_->ctx) {
        return false;
    }
    return tlab_metal_load_library(impl_->ctx, metallib_path.c_str()) != 0;
}

Tensor MetalContext::softmax(const Tensor& input) {
    if (!available()) {
        throw Error("Metal softmax: device unavailable");
    }
    if (input.rank() != 2) {
        throw Error("Metal softmax expects [rows, cols]");
    }
    const auto rows = static_cast<uint32_t>(input.shape()[0]);
    const auto cols = static_cast<uint32_t>(input.shape()[1]);
    Tensor out(input.shape(), Device::Metal);
    if (tlab_metal_softmax(impl_->ctx, input.data(), out.data(), rows, cols) != 0) {
        throw Error("Metal softmax kernel failed (metallib loaded?)");
    }
    return out;
}

Tensor MetalContext::matmul(const Tensor& a, const Tensor& b) {
    if (!available()) {
        throw Error("Metal matmul: device unavailable");
    }
    if (a.rank() != 2 || b.rank() != 2) {
        throw Error("Metal matmul expects rank-2 tensors");
    }
    const auto M = static_cast<uint32_t>(a.shape()[0]);
    const auto K = static_cast<uint32_t>(a.shape()[1]);
    const auto K2 = static_cast<uint32_t>(b.shape()[0]);
    const auto N = static_cast<uint32_t>(b.shape()[1]);
    if (K != K2) {
        throw Error("Metal matmul inner dim mismatch");
    }
    Tensor out({static_cast<std::size_t>(M), static_cast<std::size_t>(N)}, Device::Metal);
    if (tlab_metal_matmul(impl_->ctx, a.data(), b.data(), out.data(), M, N, K) != 0) {
        throw Error("Metal matmul kernel failed (metallib loaded?)");
    }
    return out;
}

}  // namespace tlab::gpu
