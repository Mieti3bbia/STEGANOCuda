#include "stegano/compute/cpu_serial_backend.hpp"
#include "operations.hpp"

#include <cstdlib>
#include <limits>

namespace stegano::compute {
namespace {

// The RS discrimination function measures variation between adjacent pixels within a horizontal
// group. For [10,10,12,12] it gives 0 + 2 + 0 = 2. We measure how flipping the middle bits
// changes that value.
int variation(int a, int b, int c, int d) {
    return std::abs(a - b) + std::abs(b - c) + std::abs(c - d);
}

void classify(domain::RsTally& tally, int before, int after) {
    // Each observation increments one class. An increase in variation after the transformation
    // classifies the original group as regular.
    if (after > before) {
        ++tally.regular;
    } else if (after < before) {
        ++tally.singular;
    } else {
        ++tally.unchanged;
    }
}

// P02 §2 uses mask [0,1,1,0]. Keep the endpoints fixed. +M swaps (0,1), (2,3), ... by adding one
// to even values and subtracting one from odd values. -M reverses the direction. The
// discrimination function allows intermediate values of -1 and 256, so compute in int without
// clipping to byte limits. The original pixels remain unchanged.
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
void cpu::observe_group(const std::uint8_t* v, domain::RsCounts& rs) {
    // Apply both masks to the original group and again with every least significant bit flipped
    // (XOR 1). All four tables describe the same physical group of four pixels.
    observe(v[0], v[1], v[2], v[3], rs.observed_positive, rs.observed_negative);
    observe(v[0] ^ 1, v[1] ^ 1, v[2] ^ 1, v[3] ^ 1, rs.inverted_positive, rs.inverted_negative);
}

domain::RawAnalysis CpuSerialBackend::analyze_raw(const domain::Image& image) {
    static_assert(std::numeric_limits<std::size_t>::digits <= 64,
                  "image size must fit the histogram counters");
    const auto& pixels = image.pixels();
    const auto width = image.width();
    cpu::validate_image(image);

    domain::RawAnalysis raw;
    // Intensity directly indexes the 256 bins. Even the row tails that RS skips contribute to
    // the histogram.
    for (auto sample : pixels) {
        ++raw.histogram[sample];
    }

    // Reference for parallel indexing. For width 5 the first group occupies indices 0..3, index
    // 4 is skipped and the second group starts at 5. Widths below 4 yield no groups.
    auto& rs = raw.rs;
    constexpr auto stride = domain::RsCounts::group_width;
    const auto columns = width - width % stride;
    rs.groups = (width / stride) * image.height();
    for (std::size_t row = 0; row < pixels.size(); row += width) {
        for (std::size_t col = 0; col < columns; col += stride) {
            const auto* v = pixels.data() + row + col;
            cpu::observe_group(v, rs);
        }
    }
    return raw;
}

} // namespace stegano::compute
