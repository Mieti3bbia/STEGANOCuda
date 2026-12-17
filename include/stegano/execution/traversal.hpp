#pragma once

// Shared index arithmetic for device kernels and host-only coverage tests.
// One-dimensional traversal passes (item_count, 1) as the extent.
#if defined(__CUDACC__) || defined(__CUDA__)
#define STEGANO_HD __host__ __device__
#else
#define STEGANO_HD
#endif

namespace stegano::execution {

struct WorkCursor {
    using Index = unsigned long long;
    Index columns, rows, x0, x, y, stride_x, stride_y;

    STEGANO_HD bool valid() const { return x < columns && y < rows; }
    STEGANO_HD Index index() const { return y * columns + x; }

    // Only called on a valid element. Subtraction bounds the next addition.
    STEGANO_HD void advance() {
        if (stride_x < columns - x) {
            x += stride_x;
        } else {
            x = x0;
            y = stride_y < rows - y ? y + stride_y : rows;
        }
    }
};

// Grid coordinates own disjoint tiles, then block coordinates own disjoint
// samples inside each clipped tile. For linear launches rows is one.
struct Mapping {
    using Index = WorkCursor::Index;
    Index columns, rows, tile_width, tile_height;

    template<class Visit>
    STEGANO_HD void visit(unsigned bx, unsigned by, unsigned gx, unsigned gy,
                          unsigned tx, unsigned ty, unsigned dx, unsigned dy, Visit fn) const {
        const Index nx = columns / tile_width + (columns % tile_width != 0);
        const Index ny = rows / tile_height + (rows % tile_height != 0);
        for (WorkCursor tile{nx, ny, bx, bx, by, gx, gy}; tile.valid(); tile.advance()) {
            const auto x = tile.x * tile_width;
            const auto y = tile.y * tile_height;
            const auto w = columns - x < tile_width ? columns - x : tile_width;
            const auto h = rows - y < tile_height ? rows - y : tile_height;
            for (WorkCursor item{w, h, tx, tx, ty, dx, dy}; item.valid(); item.advance()) {
                fn((y + item.y) * columns + x + item.x);
            }
        }
    }
};

// Each lane always supplies a live source to __shfl_sync. A self source
// denotes no partner for this step (including a short final subgroup).
STEGANO_HD inline unsigned shuffle_source(unsigned lane, unsigned available,
                                         unsigned subgroup, unsigned step) {
    return lane % subgroup < step && lane + step < available ? lane + step : lane;
}

STEGANO_HD inline unsigned next_width(unsigned live) {
    return live / 2 + live % 2;
}

} // namespace stegano::execution

#undef STEGANO_HD
