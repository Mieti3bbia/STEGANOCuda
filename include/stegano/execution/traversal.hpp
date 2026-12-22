#pragma once

// CUDA kernels and CPU coverage tests share these indexing rules. In 1D the domain has shape
// (number of elements, 1).
#if defined(__CUDACC__) || defined(__CUDA__)
#define STEGANO_HD __host__ __device__
#else
#define STEGANO_HD
#endif

namespace stegano::execution {

// Visit columns first. x0 stores the starting column for each assigned row. The naive kernel
// walks pixels or RS groups directly. The optimized path uses one cursor for tiles and a second
// cursor for elements within each tile.
struct WorkCursor {
    using Index = unsigned long long;
    Index columns, rows, x0, x, y, stride_x, stride_y;

    STEGANO_HD bool valid() const { return x < columns && y < rows; }
    STEGANO_HD Index index() const { return y * columns + x; }

    // Start at a valid item. Check the distance to the boundary before adding the stride to
    // avoid overflow. Row index rows marks the end of the domain.
    STEGANO_HD void advance() {
        if (stride_x < columns - x) {
            x += stride_x;
        } else {
            x = x0;
            y = stride_y < rows - y ? y + stride_y : rows;
        }
    }
};

// A tile is a rectangle of data. A CUDA block is a group of threads. Their dimensions may
// differ, and the grid can contain fewer or more blocks than there are tiles.
struct Mapping {
    using Index = WorkCursor::Index;
    Index columns, rows, tile_width, tile_height;

    // Round up without overflowing an intermediate sum. Host and device must agree on the tile
    // count, including partial tiles at the edges.
    STEGANO_HD Index tiles_x() const { return columns / tile_width + (columns % tile_width != 0); }
    STEGANO_HD Index tiles_y() const { return rows / tile_height + (rows % tile_height != 0); }
    STEGANO_HD Index tiles() const { return tiles_x() * tiles_y(); }

    // Step 2. Inside a tile, thread (tx, ty) advances by (dx, dy). Clip the tile at the image
    // boundary before converting each local coordinate to a linear index. With 37 columns and
    // tiles of width 16, the last tile contains only columns 32..36. M08B also uses this loop.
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
        // Step 1. Block (bx, by) visits tiles (bx + i*gx, by + j*gy). With three horizontal
        // tiles and a grid of two blocks, block 0 visits tiles 0 and 2, and block 1 visits tile
        // 1.
        WorkCursor tile{tiles_x(), tiles_y(), bx, bx, by, gx, gy};
        for (; tile.valid(); tile.advance()) {
            visit_tile(tile.x, tile.y, tx, ty, dx, dy, fn);
        }
    }
};

enum class TileSchedule { legacy, per_tile, contiguous, cyclic, dynamic };

// M08B numbers tiles in row-major order. Each range is half-open [first, end). For seven tiles
// and three blocks, contiguous assigns {0,1,2}, {3,4}, {5,6}. The first r blocks each get one
// tile from the remainder.
struct TileRange {
    using Index = WorkCursor::Index;
    Index first, end, stride;

    STEGANO_HD static TileRange fixed(TileSchedule policy, Index tiles, Index blocks, Index block) {
        if (policy == TileSchedule::contiguous) {
            const auto q = tiles / blocks, r = tiles % blocks;
            const auto start = block * q + (block < r ? block : r);
            return {start, start + q + (block < r), 1};
        }
        // Cyclic assignment gives {0,3,6}, {1,4}, {2,5}. With per_tile the planner assigns one
        // block to each tile, so this loop runs once.
        return {block, tiles, blocks};
    }

    // Dynamic scheduling issues a ticket for each request for a chunk of tiles. Check the bound
    // before multiplying. With seven tiles and chunk=3, the third claim contains only tile 6.
    // Subsequent requests return an empty range.
    STEGANO_HD static TileRange claim(Index tiles, unsigned chunk, Index ticket) {
        if (!tiles || ticket > (tiles - 1) / chunk) return {tiles, tiles, 1};
        const auto start = ticket * chunk;
        return {start, tiles - start < chunk ? tiles : start + chunk, 1};
    }
};

// Each lane must name a valid source lane for __shfl_sync. A lane without a partner in an
// incomplete final subgroup reads itself and skips the combine step.
STEGANO_HD inline unsigned shuffle_source(unsigned lane, unsigned available,
                                         unsigned subgroup, unsigned step) {
    return lane % subgroup < step && lane + step < available ? lane + step : lane;
}

STEGANO_HD inline unsigned next_width(unsigned live) {
    return live / 2 + live % 2;
}

} // namespace stegano::execution

#undef STEGANO_HD
