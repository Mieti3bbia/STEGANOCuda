#pragma once

#include "stegano/execution/traversal.hpp"

namespace stegano::compute::naive {

using Count = unsigned long long;
using Pixel = unsigned char;

struct Domain {
    Count columns, rows;
    bool spatial;
};

struct Fidelity {
    Count bit_errors, unexpected, changed, squared_error;
    unsigned maximum;
};

__device__ inline execution::WorkCursor cursor(Domain work) {
    // Direct grid-stride traversal. The first item is the thread's global
    // coordinate, and the next is one whole grid away on the same axis.
    // The optimized path applies the same idea to tiles in Mapping::visit.
    const Count x = Count(blockIdx.x) * blockDim.x + threadIdx.x;
    const Count y = Count(blockIdx.y) * blockDim.y + threadIdx.y;
    return {work.spatial ? work.columns : work.columns * work.rows,
            work.spatial ? work.rows : 1ULL, x, x, y,
            Count(gridDim.x) * blockDim.x, Count(gridDim.y) * blockDim.y};
}

__global__ void histogram(Domain work, const Pixel* data, Count* bins) {
    for (auto item = cursor(work); item.valid(); item.advance()) {
        atomicAdd(bins + data[item.index()], 1ULL);
    }
}

__device__ inline unsigned distance(int a, int b) {
    return static_cast<unsigned>(a > b ? a - b : b - a);
}

__device__ inline unsigned variation(int a, int b, int c, int d) {
    return distance(a, b) + distance(b, c) + distance(c, d);
}

__device__ inline void tally(Count* counts, unsigned before, unsigned after) {
    atomicAdd(counts + (after > before ? 0 : after < before ? 1 : 2), 1ULL);
}

__device__ inline void observe(Count* counts, int a, int b, int c, int d) {
    // M02 mask [0,1,1,0]. F-1 can produce -1 or 256, so keep signed samples.
    const int db = (b & 1) ? -1 : 1;
    const int dc = (c & 1) ? -1 : 1;
    const auto base = variation(a, b, c, d);
    tally(counts, base, variation(a, b + db, c + dc, d));
    tally(counts + 3, base, variation(a, b - db, c - dc, d));
}

__global__ void rs(Domain groups, const Pixel* data, Count width, Count* counts) {
    // groups.columns is floor(width / 4), but successive pixel rows are
    // still separated by width bytes. Never form a group across two rows.
    for (auto item = cursor(groups); item.valid(); item.advance()) {
        const auto i = item.index();
        const auto* v = data + (i / groups.columns) * width + (i % groups.columns) * 4;
        observe(counts, v[0], v[1], v[2], v[3]);
        observe(counts + 6, v[0] ^ 1, v[1] ^ 1, v[2] ^ 1, v[3] ^ 1);
    }
}

__device__ inline Pixel expected(Pixel original, Pixel decision) {
    return decision == 2 ? original : static_cast<Pixel>((original & 0xfeU) | decision);
}

__global__ void fixture(Domain work, const Pixel* cover, const Pixel* decisions, Pixel* output) {
    for (auto item = cursor(work); item.valid(); item.advance()) {
        const auto i = item.index();
        output[i] = expected(cover[i], decisions[i]);
    }
}

__global__ void fidelity(Domain work, const Pixel* cover, const Pixel* decisions,
                         const Pixel* test, Fidelity* counts) {
    for (auto item = cursor(work); item.valid(); item.advance()) {
        const auto i = item.index();
        const auto value = test[i];
        if (decisions[i] != 2 && (value & 1U) != decisions[i]) {
            atomicAdd(&counts->bit_errors, 1ULL);
        }
        if (value != expected(cover[i], decisions[i])) {
            atomicAdd(&counts->unexpected, 1ULL);
        }
        const unsigned delta = distance(value, cover[i]);
        if (delta) {
            atomicAdd(&counts->changed, 1ULL);
            atomicAdd(&counts->squared_error, Count(delta) * delta);
            atomicMax(&counts->maximum, delta);
        }
    }
}

} // namespace stegano::compute::naive
