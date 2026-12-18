#pragma once

#include <stdexcept>
#include <string>
#include <utility>

namespace tlab {

class Error : public std::runtime_error {
public:
    explicit Error(std::string message)
        : std::runtime_error(std::move(message)) {}
};

}  // namespace tlab
