#pragma once

#include "stegano/domain/analysis.hpp"
#include "stegano/domain/fixture.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace stegano::compute::cpu {

// The two CPU backends share elementary operations. Their indexing loops remain independent so
// the serial traversal can check the scheduler.
inline void validate_image(const domain::Image& image) {
    if (image.pixels().size() != domain::Image::checked_pixel_count(image.width(), image.height()))
        throw std::invalid_argument("incomplete image for analysis");
}

void observe_group(const std::uint8_t* pixels, domain::RsCounts& rs);

inline void validate_pair(const domain::Image& cover, const domain::Image& test) {
    if (cover.width() != test.width() || cover.height() != test.height() ||
        cover.pixels().size() != test.pixels().size())
        throw std::invalid_argument("incompatible image dimensions");
}

// Comparing with the expected sample measures recovery errors. Comparing with the original
// measures distortion over all pixels.
inline void record_sample(domain::RawFidelity& raw, std::uint8_t original, std::uint8_t observed,
                          std::uint8_t expected, bool selected) {
    if (selected && ((observed ^ expected) & 1)) ++raw.bit_errors;
    if (observed != expected) ++raw.unexpected_pixels;
    const auto delta = static_cast<unsigned>(std::abs(original - observed));
    if (delta) ++raw.changed_pixels;
    raw.squared_error_sum += delta * delta;
    raw.max_abs_difference = std::max(raw.max_abs_difference, delta);
}

} // namespace stegano::compute::cpu
