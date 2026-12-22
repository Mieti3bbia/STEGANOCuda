#pragma once

#include "optimized.cuh"

namespace stegano::compute::scheduled {

using gpu::Count;
using gpu::Pixel;
using execution::Mapping;
using execution::TileSchedule;
using execution::TileRange;

// M08B uses independent queues for the histogram and RS domains. next counts batches assigned to
// blocks. Optional pointers collect information in separate diagnostic passes outside the
// analysis kernel timings.
struct Queue {
    TileSchedule policy;
    unsigned chunk;
    Count* next;
    unsigned* owner{};
    unsigned* duplicate{};
    Count* attempts{};
};

__device__ inline Count block_id() { return Count(blockIdx.y) * gridDim.x + blockIdx.x; }

// One task corresponds to one tile. All threads of a block visit the same sequence of tiles.
// Work inside the tile depends on threadIdx and stays identical across all four policies,
// isolating block assignment in the comparison.
template<class Visit>
__device__ inline void tasks(Mapping m, Queue q, Visit visit) {
    __shared__ Count ticket;
    const auto b = block_id();
    const auto count = m.tiles();
    const auto blocks = Count(gridDim.x) * gridDim.y;
    const bool leader = optimized::rank() == 0;
    for (;;) {
        TileRange range;
        if (q.policy == TileSchedule::dynamic) {
            // Only thread 0 claims a batch with a global atomic operation. The old counter value
            // identifies the batch. With chunk=3, ticket 2 assigns tiles 6, 7 and 8 if present.
            // attempts includes the final request after the queue empties.
            if (leader) {
                ticket = atomicAdd(q.next, 1ULL);
                if (q.attempts) ++q.attempts[b];
            }
            __syncthreads();
            // The barrier makes the shared ticket visible. The entire block decides whether to
            // exit together so no threads remain waiting.
            range = TileRange::claim(count, q.chunk, ticket);
            if (range.first == count) break;
        } else {
            // For static policies, traversal.hpp assigns one tile, a contiguous range or a
            // cyclic sequence to the block. These policies never access the global queue
            // counter.
            range = TileRange::fixed(q.policy, count, blocks, b);
        }
        for (auto id = range.first; id < range.end; id += range.stride) {
            // Diagnostics store block ID + 1 because zero means unvisited. atomicCAS preserves
            // the first owner and flags every second visit, even from the same block.
            if (leader && q.owner && atomicCAS(q.owner + id, 0U, unsigned(b + 1)) != 0)
                atomicExch(q.duplicate, 1U);
            visit(id);
        }
        if (q.policy != TileSchedule::dynamic) break;
        // Even a fast warp must wait until the other warps have finished using the ticket before
        // the next claim. Threads without elements on the tile boundary also participate.
        __syncthreads();
    }
}

template<class Visit>
__device__ inline void traverse(Mapping m, Queue q, Visit visit) {
    // tasks selects the block that receives a tile. visit_tile assigns elements within the tile
    // to threads. Each thread of a 32×8 block visits four elements of a full 64×16 tile. The
    // last row or column may have fewer elements.
    tasks(m, q, [&](Count id) {
        // Convert the linear ID to a tile column and row. The remaining mapping follows the
        // optimized M05 path.
        m.visit_tile(id % m.tiles_x(), id / m.tiles_x(), threadIdx.x, threadIdx.y,
                     blockDim.x, blockDim.y, visit);
    });
}

// Shared counters survive tile changes. Publish once per block even when blocks claim different
// numbers of tickets.
__global__ void histogram(Mapping m, Queue q, const Pixel* data, Count* bins,
                          unsigned replicas, unsigned pitch) {
    extern __shared__ Count hist[];
    auto* local = optimized::clear_histogram(hist, replicas, pitch);
    traverse(m, q, [&](Count i) { atomicAdd(local + data[i], 1ULL); });
    optimized::flush_histogram(hist, bins, nullptr, replicas, pitch);
}

// Each thread keeps its twelve counters across all tiles assigned to the block. Use the same
// reduction as the optimized path.
__global__ void rs(Mapping m, Queue q, const Pixel* data, Count width, Count* result,
                   optimized::Method method, unsigned subgroup) {
    Count sums[gpu::rs_fields]{};
    traverse(m, q, [&](Count i) { optimized::observe_group(sums, data, width, i); });
    optimized::reduce(sums, result, method, subgroup);
}

// Run a separate control with the same policy, grid, block shape and shared memory reservation.
// Summing IDs plus one makes visits observable without loading pixels. This compares scheduling
// costs. Do not automatically subtract it from analysis time.
__global__ void control(Mapping m, Queue q, Count* sums) {
    Count value = 0;
    tasks(m, q, [&](Count id) { value += id + 1; });
    if (optimized::rank() == 0) sums[block_id()] = value;
}

} // namespace stegano::compute::scheduled
