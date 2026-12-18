#pragma once

#include "transformer/core/device.hpp"
#include "transformer/core/error.hpp"

#include <cstddef>
#include <numeric>
#include <vector>

namespace tlab {

class Tensor {
public:
    Tensor() = default;

    Tensor(std::vector<std::size_t> shape, Device device = Device::CPU)
        : shape_(std::move(shape)), device_(device), data_(numel(), 0.0f) {
        if (shape_.empty()) {
            throw Error("Tensor shape must be non-empty");
        }
    }

    Tensor(std::vector<std::size_t> shape, std::vector<float> data,
           Device device = Device::CPU)
        : shape_(std::move(shape)), device_(device), data_(std::move(data)) {
        if (shape_.empty()) {
            throw Error("Tensor shape must be non-empty");
        }
        if (data_.size() != numel()) {
            throw Error("Tensor data size does not match shape");
        }
    }

    [[nodiscard]] const std::vector<std::size_t>& shape() const { return shape_; }
    [[nodiscard]] Device device() const { return device_; }
    [[nodiscard]] std::size_t rank() const { return shape_.size(); }

    [[nodiscard]] std::size_t numel() const {
        if (shape_.empty()) {
            return 0;
        }
        return std::accumulate(shape_.begin(), shape_.end(), std::size_t{1},
                               std::multiplies<std::size_t>{});
    }

    [[nodiscard]] float* data() { return data_.data(); }
    [[nodiscard]] const float* data() const { return data_.data(); }
    [[nodiscard]] std::vector<float>& storage() { return data_; }
    [[nodiscard]] const std::vector<float>& storage() const { return data_; }

    [[nodiscard]] float& at(std::size_t index) { return data_.at(index); }
    [[nodiscard]] float at(std::size_t index) const { return data_.at(index); }

    void fill(float value) { std::fill(data_.begin(), data_.end(), value); }

    [[nodiscard]] Tensor to(Device device) const {
        Tensor out(shape_, data_, device);
        return out;
    }

private:
    std::vector<std::size_t> shape_;
    Device device_ = Device::CPU;
    std::vector<float> data_;
};

}  // namespace tlab
