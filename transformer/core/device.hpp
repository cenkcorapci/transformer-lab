#pragma once

#include <string_view>

namespace tlab {

enum class Device {
    CPU,
    Metal,
};

inline constexpr std::string_view device_name(Device d) {
    switch (d) {
        case Device::CPU:
            return "cpu";
        case Device::Metal:
            return "metal";
    }
    return "unknown";
}

}  // namespace tlab
