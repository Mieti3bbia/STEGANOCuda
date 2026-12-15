#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace stegano::domain {

// One byte per sample, contiguous rows with no padding.
class Image {
public:
    using Pixels = std::vector<std::uint8_t>;

    Image(std::size_t width, std::size_t height, Pixels pixels);

    static std::size_t checked_pixel_count(std::size_t width, std::size_t height);

    std::size_t width() const noexcept { return width_; }
    std::size_t height() const noexcept { return height_; }
    const Pixels& pixels() const noexcept { return pixels_; }

private:
    std::size_t width_;
    std::size_t height_;
    Pixels pixels_;
};

} // namespace stegano::domain
