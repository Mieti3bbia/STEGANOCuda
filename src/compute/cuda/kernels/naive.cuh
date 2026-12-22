#pragma once

#include "pixel_ops.cuh"
#include "stegano/execution/traversal.hpp"

// M04 is the GPU reference. In naive_pipeline.cuh the CPU transfers a whole image and clears the
// counters once. The __global__ functions here are the entry points for CUDA threads. Those
// threads call __device__ functions directly.
namespace stegano::compute::naive {

using gpu::Count;
using gpu::Pixel;

// The kernel determines the unit of work. A histogram column represents one pixel. An RS column
// represents one complete horizontal group of four pixels.
struct Domain {
    Count columns, rows;
    bool spatial;
};

struct Fidelity {
    Count bit_errors, unexpected, changed, squared_error;
    unsigned maximum;
};

__device__ inline execution::WorkCursor cursor(Domain work) {
    // Step 1. Convert local thread coordinates to global coordinates on each axis. Cast to Count
    // before multiplying to prevent 32-bit overflow on large grids.
    const Count x = Count(blockIdx.x) * blockDim.x + threadIdx.x;
    const Count y = Count(blockIdx.y) * blockDim.y + threadIdx.y;
    // Step 2. Flatten the domain into one row in 1D or preserve the geometry in 2D.
    // WorkCursor::advance skips a whole grid at each step. With three 1D blocks of 32 threads,
    // thread 5 of block 1 visits 37, 133, 229... until it reaches the domain boundary.
    return {work.spatial ? work.columns : work.columns * work.rows,
            work.spatial ? work.rows : 1ULL, x, x, y,
            Count(gridDim.x) * blockDim.x, Count(gridDim.y) * blockDim.y};
}

// Perform one global atomic update per pixel. When two threads read the same intensity,
// atomicAdd preserves both contributions. A constant image makes every thread compete for one
// address. M05 explores how aggregation reduces this contention.
__global__ void histogram(Domain work, const Pixel* data, Count* bins) {
    // item.index() identifies the pixel position. Its intensity data[...] selects one of 256
    // counters. With 5×6 pixels and 32 threads in 1D, indices 30 and 31 fail the first valid()
    // check. Each remaining thread contributes once.
    for (auto item = cursor(work); item.valid(); item.advance()) {
        atomicAdd(bins + data[item.index()], 1ULL);
    }
}

// The counts pointer already skips the 256 bins. Each group issues four global updates, one for
// each image and mask combination. Skip the launch when width < 4 because there are no complete
// groups.
__global__ void rs(Domain groups, const Pixel* data, Count width, Count* counts) {
    // The same 5×6 image has just six RS work items. Group index 2 starts at pixel 10 since each
    // five-pixel row contains one group. Pixel 14 still contributes to the histogram.
    for (auto item = cursor(groups); item.valid(); item.advance()) {
        gpu::observe_group(counts, data, width, groups.columns, item.index(),
            [](Count* triple, unsigned before, unsigned after) {
                // An increase in variation means regular (0), a decrease means singular (1), and
                // a tie means unchanged (2).
                const auto category = after > before ? 0 : after < before ? 1 : 2;
                atomicAdd(triple + category, 1ULL);
            });
    }
}

// Each index has one owner. Writes to separate output[i] elements need no atomics or barriers.
__global__ void fixture(Domain work, const Pixel* cover, const Pixel* decisions, Pixel* output) {
    for (auto item = cursor(work); item.valid(); item.advance()) {
        const auto i = item.index();
        output[i] = gpu::expected(cover[i], decisions[i]);
    }
}

// Check two properties. bit_errors counts incorrect LSBs only at selected pixels. unexpected
// compares the full expected sample across the image, detecting changes to any of the upper
// seven bits as well.
__global__ void fidelity(Domain work, const Pixel* cover, const Pixel* decisions,
                         const Pixel* test, Fidelity* counts) {
    for (auto item = cursor(work); item.valid(); item.advance()) {
        const auto i = item.index();
        const auto value = test[i];
        if (decisions[i] != 2 && (value & 1U) != decisions[i]) {
            atomicAdd(&counts->bit_errors, 1ULL);
        }
        if (value != gpu::expected(cover[i], decisions[i])) {
            atomicAdd(&counts->unexpected, 1ULL);
        }
        // The remaining three metrics compare the test image with the original. A zero delta
        // leaves the sum, maximum and changed-pixel count unchanged.
        const unsigned delta = gpu::distance(value, cover[i]);
        if (delta) {
            atomicAdd(&counts->changed, 1ULL);
            atomicAdd(&counts->squared_error, Count(delta) * delta);
            atomicMax(&counts->maximum, delta);
        }
    }
}

} // namespace stegano::compute::naive
