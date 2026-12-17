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

} // namespace stegano::execution

#undef STEGANO_HD
