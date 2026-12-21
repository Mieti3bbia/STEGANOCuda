#pragma once

#include "optimized.cuh"

namespace stegano::compute::scheduled {

using naive::Count;
using naive::Pixel;
using execution::Mapping;
using execution::TileSchedule;
using execution::TileRange;

// The two analysis kernels have separate queues. Diagnostic buffers are
// absent from the timed path. A zero owner denotes an unvisited tile.
struct Queue {
    TileSchedule policy;
    unsigned chunk;
    Count* next;
    unsigned* owner{};
    unsigned* duplicate{};
    Count* attempts{};
};

__device__ inline Count block_id() { return Count(blockIdx.y) * gridDim.x + blockIdx.x; }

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
            // One atomic per claim, including the final failed attempt.
            // Broadcast to all threads before testing for the uniform exit.
            if (leader) {
                ticket = atomicAdd(q.next, 1ULL);
                if (q.attempts) ++q.attempts[b];
            }
            __syncthreads();
            range = TileRange::claim(count, q.chunk, ticket);
            if (range.first == count) break;
        } else {
            range = TileRange::fixed(q.policy, count, blocks, b);
        }
        for (auto id = range.first; id < range.end; id += range.stride) {
            if (leader && q.owner && atomicCAS(q.owner + id, 0U, unsigned(b + 1)) != 0)
                atomicExch(q.duplicate, 1U);
            visit(id);
        }
        if (q.policy != TileSchedule::dynamic) break;
        // A fast warp must not replace the ticket while a slower warp is
        // still reading it. Idle lanes also reach both block barriers.
        __syncthreads();
    }
}

template<class Visit>
__device__ inline void traverse(Mapping m, Queue q, Visit visit) {
    tasks(m, q, [&](Count id) {
        m.visit_tile(id % m.tiles_x(), id / m.tiles_x(), threadIdx.x, threadIdx.y,
                     blockDim.x, blockDim.y, visit);
    });
}

__global__ void histogram(Mapping m, Queue q, const Pixel* data, Count* bins,
                          unsigned replicas, unsigned pitch) {
    extern __shared__ Count hist[];
    auto* local = optimized::clear_histogram(hist, replicas, pitch);
    traverse(m, q, [&](Count i) { atomicAdd(local + data[i], 1ULL); });
    optimized::flush_histogram(hist, bins, nullptr, replicas, pitch);
}

__global__ void rs(Mapping m, Queue q, const Pixel* data, Count width, Count* result,
                   optimized::Method method, unsigned subgroup) {
    Count sums[12]{};
    traverse(m, q, [&](Count i) { optimized::observe_group(sums, data, width, i); });
    optimized::reduce(sums, result, method, subgroup);
}

// Matched scheduling control: same task loop, grid, shared reservation and
// block shape. Keep a checksum observable, without pixel reads or bin atomics.
__global__ void control(Mapping m, Queue q, Count* sums) {
    Count value = 0;
    tasks(m, q, [&](Count id) { value += id + 1; });
    if (optimized::rank() == 0) sums[block_id()] = value;
}

} // namespace stegano::compute::scheduled
