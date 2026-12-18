#pragma once

#include "transformer/core/tensor.hpp"

#include <memory>
#include <string>

namespace tlab::gpu {

class MetalContext {
public:
    MetalContext();
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    [[nodiscard]] bool available() const;
    [[nodiscard]] std::string device_name() const;

    // Load a compiled metallib from disk. Returns false on failure.
    bool load_library(const std::string& metallib_path);

    // Softmax on Metal; falls back is not used — caller checks available().
    Tensor softmax(const Tensor& input);

    // Matmul on Metal for rank-2 float tensors.
    Tensor matmul(const Tensor& a, const Tensor& b);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tlab::gpu
