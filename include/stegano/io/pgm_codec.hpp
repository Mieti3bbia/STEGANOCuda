#pragma once

#include "stegano/domain/image.hpp"

#include <filesystem>

namespace stegano::io {

class PgmCodec {
public:
    // Read exactly one binary grayscale image with maxval 255.
    static domain::Image read(const std::filesystem::path& path);

    // Create a new file exclusively. Existing destinations are never overwritten.
    static void write(const std::filesystem::path& path, const domain::Image& image);
};

} // namespace stegano::io
