#pragma once

// Shared index arithmetic for device kernels and host-only coverage tests.
// One-dimensional traversal passes (item_count, 1) as the extent.
#if defined(__CUDACC__) || defined(__CUDA__)
#define STEGANO_HD __host__ __device__
#else
#define STEGANO_HD
#endif

namespace stegano::execution {

// Iterate over one worker's coordinates, moving right first. x0 remembers
// the worker's first column so that the next row starts at the same offset.
// The naive kernels use image coordinates directly. Mapping below uses the
// same iteration twice, once for blocks and once for threads inside a block.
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

// A tile is one rectangular region of work. Its size can differ from the
// thread block (explicit tiling or multiple elements per thread). The grid
// may also be smaller or larger than the number of tiles.
struct Mapping {
    using Index = WorkCursor::Index;
    Index columns, rows, tile_width, tile_height;

    // Round up without adding tile_size - 1 to a potentially large extent.
    // resolve_grid() on the host and visit() on the GPU count the same tiles.
    STEGANO_HD Index tiles_x() const { return columns / tile_width + (columns % tile_width != 0); }
    STEGANO_HD Index tiles_y() const { return rows / tile_height + (rows % tile_height != 0); }
    STEGANO_HD Index tiles() const { return tiles_x() * tiles_y(); }

    // Both legacy traversal and M08B use the same clipped rectangle and
    // intra-block strides. Only the source of the tile coordinates changes.
    template<class Visit>
    STEGANO_HD void visit_tile(Index column, Index row, unsigned tx, unsigned ty,
                               unsigned dx, unsigned dy, Visit fn) const {
        const auto left = column * tile_width;
        const auto top = row * tile_height;
        const auto width = columns - left < tile_width ? columns - left : tile_width;
        const auto height = rows - top < tile_height ? rows - top : tile_height;
        WorkCursor item{width, height, tx, tx, ty, dx, dy};
        for (; item.valid(); item.advance()) {
            fn((top + item.y) * columns + left + item.x);
        }
    }

    template<class Visit>
    STEGANO_HD void visit(unsigned bx, unsigned by, unsigned gx, unsigned gy,
                          unsigned tx, unsigned ty, unsigned dx, unsigned dy, Visit fn) const {
        // 1. Block (bx, by) owns tiles (bx + i*gx, by + j*gy). With a
        //    smaller manual grid the same block visits several regions.
        WorkCursor tile{tiles_x(), tiles_y(), bx, bx, by, gx, gy};
        for (; tile.valid(); tile.advance()) {
            visit_tile(tile.x, tile.y, tx, ty, dx, dy, fn);
        }
    }
};

enum class TileSchedule { legacy, per_tile, contiguous, cyclic, dynamic };

// Linear tile IDs run across the image first. The first remainder blocks
// get one extra tile. Device code and coverage tests share this arithmetic.
struct TileRange {
    using Index = WorkCursor::Index;
    Index first, end, stride;

    STEGANO_HD static TileRange fixed(TileSchedule policy, Index tiles, Index blocks, Index block) {
        if (policy == TileSchedule::contiguous) {
            const auto q = tiles / blocks, r = tiles % blocks;
            const auto start = block * q + (block < r ? block : r);
            return {start, start + q + (block < r), 1};
        }
        // With exactly one block per tile this is a single visit.
        return {block, tiles, blocks};
    }

    // The global queue counts tickets, not pixels. Reject exhausted tickets
    // before multiplying, even for an oversized last claim.
    STEGANO_HD static TileRange claim(Index tiles, unsigned chunk, Index ticket) {
        if (!tiles || ticket > (tiles - 1) / chunk) return {tiles, tiles, 1};
        const auto start = ticket * chunk;
        return {start, tiles - start < chunk ? tiles : start + chunk, 1};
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
