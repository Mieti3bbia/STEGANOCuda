#include "stegano/compute/cpu_serial_backend.hpp"

#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace stegano::compute {
namespace {

int variation(int a, int b, int c, int d) {
    return std::abs(a - b) + std::abs(b - c) + std::abs(c - d);
}

void classify(domain::RsTally& tally, int before, int after) {
    if (after > before) {
        ++tally.regular;
    } else if (after < before) {
        ++tally.singular;
    } else {
        ++tally.unchanged;
    }
}

// P02 section 2, mask [0, 1, 1, 0]. The negative mask can yield -1 or 256.
void observe(int a, int b, int c, int d, domain::RsTally& positive, domain::RsTally& negative) {
    const int base = variation(a, b, c, d);
    const int db = (b & 1) ? -1 : 1;
    const int dc = (c & 1) ? -1 : 1;
    classify(positive, base, variation(a, b + db, c + dc, d));
    classify(negative, base, variation(a, b - db, c - dc, d));
}

} // namespace

// Share only the arithmetic for one complete group. The serial row walk
// remains an independent reference for the threaded index mapping.
void observe_group(const std::uint8_t* v, domain::RsCounts& rs) {
    observe(v[0], v[1], v[2], v[3], rs.observed_positive, rs.observed_negative);
    observe(v[0] ^ 1, v[1] ^ 1, v[2] ^ 1, v[3] ^ 1, rs.inverted_positive, rs.inverted_negative);
}

domain::RawAnalysis CpuSerialBackend::analyze_raw(const domain::Image& image) {
    static_assert(std::numeric_limits<std::size_t>::digits <= 64,
                  "image size must fit the histogram counters");
    const auto& pixels = image.pixels();
    const auto width = image.width();
    if (pixels.size() != domain::Image::checked_pixel_count(width, image.height())) {
        throw std::invalid_argument("incomplete image for analysis");
    }

    domain::RawAnalysis raw;
    for (auto sample : pixels) {
        ++raw.histogram[sample];
    }

    // This serial loop is the reference for the CUDA group mapping.
    // Advance to the next row by the full width, even on a partial tail.
    auto& rs = raw.rs;
    constexpr auto stride = domain::RsCounts::group_width;
    const auto columns = width - width % stride;
    rs.groups = (width / stride) * image.height();
    for (std::size_t row = 0; row < pixels.size(); row += width) {
        for (std::size_t col = 0; col < columns; col += stride) {
            const auto* v = pixels.data() + row + col;
            observe_group(v, rs);
        }
    }
    return raw;
}

} // namespace stegano::compute
