#pragma once

#include <cuda_runtime.h>
#include "stegano/domain/analysis.hpp"

// M04, M05 and M08B share these elementary operations. Given the same index, each variant must
// read the same pixels and classify the same group. The calling kernel chooses where to
// accumulate contributions.
namespace stegano::compute::gpu {

using Count = unsigned long long;  // 64-bit counters compatible with atomicAdd.
using Pixel = unsigned char;       // 8-bit PGM samples in the range 0..255.
inline constexpr unsigned histogram_bins = 256;
inline constexpr unsigned rs_fields = 4 * 3;
inline constexpr unsigned fidelity_fields = 5;

__device__ inline unsigned distance(int a, int b) {
    return static_cast<unsigned>(a > b ? a - b : b - a);
}

// The RS discrimination function measures variation between neighbors. For [10, 12, 12, 11] it
// gives |10-12| + |12-12| + |12-11| = 3.
__device__ inline unsigned variation(int a, int b, int c, int d) {
    return distance(a, b) + distance(b, c) + distance(c, d);
}

// The callback takes the start of a triple and two variations. M04 updates global counters
// atomically. M05 and M08B update private thread counters. Each kernel's callback type is known
// at compile time.
template<class Tally>
__device__ inline void observe_group(Count* counts, const Pixel* data, Count width,
                                     Count groups_per_row, Count i, Tally tally) {
    constexpr auto stride = domain::RsCounts::group_width;
    static_assert(stride == 4, "RS mask [0,1,1,0] requires four samples");

    // i is a group index. A five-pixel row contains only one complete group. Group 1 begins at
    // pixel 5, leaving pixel 4 to the histogram alone. The caller excludes empty domains.
    const auto* v = data + (i / groups_per_row) * width + (i % groups_per_row) * stride;

    const auto observe = [&](Count* out, int a, int b, int c, int d) {
        // Mask M = [0,1,1,0] changes only the middle samples. +M flips the least significant
        // bit. -M applies the opposite displacement. Use int to represent -1 and 256 under -M.
        const int db = (b & 1) ? -1 : 1;
        const int dc = (c & 1) ? -1 : 1;
        const auto base = variation(a, b, c, d);
        tally(out,     base, variation(a, b + db, c + dc, d));
        tally(out + 3, base, variation(a, b - db, c - dc, d));
    };

    // Always use the same order for the four triples (regular, singular, unchanged). The second
    // pair repeats the test with all four LSBs flipped in local registers. The image in memory
    // stays intact.
    observe(counts,     v[0],     v[1],     v[2],     v[3]);
    observe(counts + 6, v[0] ^ 1, v[1] ^ 1, v[2] ^ 1, v[3] ^ 1);
}

// The CPU prepares one decision per pixel with a reproducible seed. A value of 2 preserves the
// sample. Values 0 or 1 replace only the least significant bit.
__device__ inline Pixel expected(Pixel original, Pixel decision) {
    return decision == 2 ? original : static_cast<Pixel>((original & 0xfeU) | decision);
}

} // namespace stegano::compute::gpu
