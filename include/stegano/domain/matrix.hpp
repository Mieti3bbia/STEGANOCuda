#pragma once

#include "stegano/domain/image.hpp"

#include <optional>
#include <string>

namespace stegano::domain {

struct MatrixConfig {
    std::string distribution;
    std::size_t width{}, height{};
    std::optional<std::uint32_t> seed;
    std::optional<std::uint8_t> intensity;
};

void validate_matrix(const MatrixConfig& config);
Image synthetic_matrix(const MatrixConfig& config);

} // namespace stegano::domain
