#pragma once

#include <filesystem>
#include <string_view>

namespace stegano::io {

// Write the two parts consecutively without copying the raster into a string.
void write_new(const std::filesystem::path& path, std::string_view first,
               std::string_view second = {});

} // namespace stegano::io
