#include "stegano/domain/image.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace stegano::domain {

std::size_t Image::checked_pixel_count(std::size_t width, std::size_t height) {
    if (width == 0 || height == 0) {
        throw std::invalid_argument("image dimensions must be positive");
    }
    if (width > std::numeric_limits<std::size_t>::max() / height) {
        throw std::overflow_error("image dimensions overflow the pixel count");
    }
    return width * height;
}

Image::Image(std::size_t width, std::size_t height, Pixels pixels)
    : width_(width), height_(height), pixels_(std::move(pixels)) {
    if (pixels_.size() != checked_pixel_count(width_, height_)) {
        throw std::invalid_argument("pixel count must equal width times height");
    }
}

} // namespace stegano::domain
