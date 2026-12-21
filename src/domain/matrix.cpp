#include "stegano/domain/matrix.hpp"

#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace stegano::domain {

void validate_matrix(const MatrixConfig& config) {
    const auto& d = config.distribution;
    const bool random = d == "uniform" || d == "binary" || d == "skewed" || d == "mixed";
    if (!random && d != "constant" && d != "checkerboard" && d != "gradient") {
        throw std::invalid_argument("unknown synthetic distribution: " + d);
    }
    if (random != config.seed.has_value()) {
        throw std::invalid_argument("--seed is required only for uniform, mixed, binary and skewed matrices");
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
        // Mixed keeps the exact multiset of the seeded uniform image.
        // Emit half of each bin in long runs, keeping the remaining samples
        // interleaved. This changes local contention and RS neighbourhoods.
        std::size_t bins[256]{};
        for (auto& sample : pixels) {
            const auto word = engine();
            if (d == "uniform" || d == "mixed") {
                sample = static_cast<std::uint8_t>(word >> 56);
                if (d == "mixed") ++bins[sample];
            } else {
                const bool high = d == "binary" ? (word >> 63) != 0 : (word >> 61) == 7;
                sample = high ? 255 : 0;
            }
        }
        if (d == "mixed") {
            std::size_t remaining[256]{};
            for (unsigned i = 0; i < 256; ++i) remaining[i] = bins[i] / 2;
            std::size_t tail = n;
            for (std::size_t i = n; i != 0; --i) {
                const auto v = pixels[i-1];
                if (remaining[v]) --remaining[v];
                else pixels[--tail] = v;
            }
            std::size_t start = 0;
            for (unsigned i = 0; i < 256; ++i)
                for (std::size_t j = 0; j < bins[i] / 2; ++j) pixels[start++] = static_cast<std::uint8_t>(i);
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
