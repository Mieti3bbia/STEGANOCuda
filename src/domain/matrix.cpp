#include "stegano/domain/matrix.hpp"

#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace stegano::domain {

void validate_matrix(const MatrixConfig& config) {
    const auto& d = config.distribution;
    const bool random = d == "uniform" || d == "binary" || d == "skewed";
    if (!random && d != "constant" && d != "checkerboard" && d != "gradient") {
        throw std::invalid_argument("unknown synthetic distribution: " + d);
    }
    if (random != config.seed.has_value()) {
        throw std::invalid_argument("--seed is required only for uniform, binary and skewed matrices");
    }
    if (config.intensity && d != "constant") {
        throw std::invalid_argument("--intensity requires a constant matrix");
    }

    const auto width = config.width;
    const auto pixels = Image::checked_pixel_count(width, config.height);
    if (pixels > Image::Pixels{}.max_size()) throw std::length_error("matrix exceeds supported buffer size");
    if (d == "gradient" && width - 1 > std::numeric_limits<std::uint64_t>::max() / 255) {
        throw std::overflow_error("gradient numerator overflow");
    }
}

Image synthetic_matrix(const MatrixConfig& config) {
    validate_matrix(config);
    const auto& d = config.distribution;
    const auto width = config.width;
    const auto n = width * config.height; // Checked before allocation in validate_matrix().
    Image::Pixels pixels(n, config.intensity.value_or(0));
    if (config.seed) {
        std::mt19937_64 engine(*config.seed);
        for (auto& sample : pixels) {
            const auto word = engine();
            if (d == "uniform") {
                sample = static_cast<std::uint8_t>(word >> 56);
            } else {
                const bool high = d == "binary" ? (word >> 63) != 0 : (word >> 61) == 7;
                sample = high ? 255 : 0;
            }
        }
    } else if (d != "constant") {
        for (std::size_t i = 0; i < n; ++i) {
            const auto x = i % width;
            if (d == "checkerboard") {
                pixels[i] = ((x ^ (i / width)) & 1U) ? 255 : 0;
            } else if (width > 1) {
                pixels[i] = static_cast<std::uint8_t>(255ULL * x / (width - 1));
            }
        }
    }
    return Image(width, config.height, std::move(pixels));
}

} // namespace stegano::domain
