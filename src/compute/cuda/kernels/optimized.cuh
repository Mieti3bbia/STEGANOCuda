#pragma once

#include "pixel_ops.cuh"
#include "stegano/execution/traversal.hpp"

namespace stegano::compute::optimized {

using gpu::Count;
using gpu::Pixel;
using execution::Mapping;

// M05 supports 2D blocks. Number threads with x varying fastest for cooperative work. In an 8 ×
// 4 block, thread (3, 1) has rank 11. All 32 threads belong to one warp. This rank is local to
// the block.
__device__ inline unsigned rank() { return threadIdx.y * blockDim.x + threadIdx.x; }
__device__ inline unsigned size() { return blockDim.x * blockDim.y; }

template<class Visit>
__device__ inline void traverse(Mapping work, Visit fn) {
    // Mapping::visit in traversal.hpp runs two loops. The first assigns tiles to blocks with
    // stride gridDim. The second assigns tile elements to threads with stride blockDim. With a
    // 16 × 4 tile and an 8 × 4 block, thread (3, 1) visits (3, 1) and (11, 1) if both columns
    // exist. fn receives the absolute index in the kernel domain.
    work.visit(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y,
               threadIdx.x, threadIdx.y, blockDim.x, blockDim.y, fn);
}

// 1. The global strategy compresses consecutive equal intensities in each thread's traversal
// order. The sequence 7, 7, 3 needs two updates (+2 in bin 7 and +1 in bin 3). The last run
// still needs to be flushed when the loop ends.
__global__ void global_histogram(Mapping work, const Pixel* data, Count* bins) {
    Count pending = 0;
    unsigned last = 0;
    traverse(work, [&](Count i) {
        const unsigned bin = data[i];
        if (pending && bin != last) {
            atomicAdd(bins + last, pending);
            pending = 0;
        }
        last = bin;
        ++pending;
    });
    if (pending) atomicAdd(bins + last, pending);
}

// 2. The warp strategy elects a single writer for threads in the same subgroup with the same
// current value. The key combines the subgroup number and the eight pixel bits. Different
// subgroups can update the same bin independently.
__global__ void warp_histogram(Mapping work, const Pixel* data, Count* bins, unsigned subgroup) {
    const unsigned lane = rank() % 32;
    traverse(work, [&](Count i) {
        const unsigned bin = data[i];
        const unsigned key = (lane / subgroup) * 256 + bin;
        // Some lanes may be inactive at the boundary. Only lanes in mask participate in this
        // instruction. Splitting a group can issue additional atomics while preserving exactly
        // one contribution per pixel.
        const unsigned mask = __activemask();
#if __CUDA_ARCH__ >= 700
        const unsigned peers = __match_any_sync(mask, key);
#else
        // On devices before Volta, broadcast one key at a time and use a ballot to collect
        // matching lanes. Each round removes at least the selected lane from the search.
        unsigned remaining = mask, peers = 0;
        while (remaining) {
            const unsigned selected = __shfl_sync(mask, key, __ffs(remaining) - 1);
            const unsigned same = __ballot_sync(mask, selected == key);
            if (selected == key) peers = same;
            remaining &= ~same;
        }
#endif
        // __ffs numbers bits from 1. Subtract one to identify the leader lane. It adds the
        // number of set bits in peers to the global counter.
        if (lane == unsigned(__ffs(peers) - 1)) atomicAdd(bins + bin, Count(__popc(peers)));
    });
}

// 3 and 4. Both block and partial keep counters in shared memory private to the block.
// Initialize them once for all tiles assigned to that block. Replicas spread concurrent updates
// to the same bin across several addresses.
__device__ inline Count* clear_histogram(Count* hist, unsigned replicas, unsigned pitch) {
    const unsigned tid = rank();
    // Clear replicas cooperatively. Even threads without valid pixels reach the barrier so no
    // increment can precede the last reset.
    for (unsigned i = tid; i < replicas * pitch; i += size()) hist[i] = 0;
    __syncthreads();
    // pitch = 256 + padding. Padding separates rows in memory without adding gray levels. Each
    // thread receives the base address of its replica.
    return hist + (tid % replicas) * pitch;
}

// Wait until every warp in the block has completed its shared-memory increments before reading
// counters from other warps.
__device__ inline void flush_histogram(const Count* hist, Count* bins, Count* partials,
                                       unsigned replicas, unsigned pitch) {
    __syncthreads();
    const unsigned tid = rank();

    // One thread per block sums all replicas of each bin. With block it updates the global total
    // only for nonzero sums. With partial it writes all 256 values, including zeros, to a row
    // owned exclusively by the block. That row needs no global atomic updates.
    const Count block = Count(blockIdx.y) * gridDim.x + blockIdx.x;
    for (unsigned bin = tid; bin < 256; bin += size()) {
        Count total = 0;
        for (unsigned r = 0; r < replicas; ++r) total += hist[r * pitch + bin];
        if (partials) partials[block * 256 + bin] = total;
        else if (total) atomicAdd(bins + bin, total);
    }
}

// The third launch argument reserves shared memory for hist in bytes. Local atomicAdd is still
// necessary because two threads can select the same replica and bin.
__global__ void shared_histogram(Mapping work, const Pixel* data, Count* bins, Count* partials,
                                 unsigned replicas, unsigned pitch) {
    // Follow the same pixel as in the naive kernel. The increment now targets local. If a block
    // visits 30 identical pixels, block aggregation can publish their sum with one global
    // update. Threads without pixels must still reach the clear and flush barriers.
    extern __shared__ Count hist[];
    auto* local = clear_histogram(hist, replicas, pitch);
    traverse(work, [&](Count i) { atomicAdd(local + data[i], 1ULL); });
    flush_histogram(hist, bins, partials, replicas, pitch);
}

// Only partial launches this kernel. The preceding kernel finished all rows in the same stream.
// A thread sums the block contributions for each assigned column. Adjacent lanes read adjacent
// counters in each row. The grid stride covers all 256 bins even with very few threads.
__global__ void merge(const Count* partials, Count blocks, Count* bins) {
    const Count stride = Count(gridDim.x) * blockDim.x;
    for (Count bin = Count(blockIdx.x) * blockDim.x + threadIdx.x; bin < 256; bin += stride) {
        Count total = 0;
        for (Count b = 0; b < blocks; ++b) total += partials[b * 256 + bin];
        bins[bin] = total;
    }
}

// generate applies decisions already computed on the CPU. Exclusive index ownership allows
// independent writes and makes the output reproducible across tile shapes.
__global__ void fixture(Mapping work, const Pixel* cover, const Pixel* decisions, Pixel* output) {
    traverse(work, [&](Count i) { output[i] = gpu::expected(cover[i], decisions[i]); });
}

// RS sums 12 counters (4 tests × 3 outcomes). For verify, sum the first four fields and keep the
// largest absolute error in the fifth. Zero is the identity for both operations here.
template<int N>
__device__ inline Count combine(int field, Count a, Count b) {
    return N == gpu::fidelity_fields && field == 4 ? (a > b ? a : b) : a + b;
}

enum class Method { thread, shuffle, shared };

// Reduce private results. In thread mode each thread publishes its values. Shared memory uses
// one leader per block, shuffle one per subgroup. The final combination across blocks always
// uses global atomics.
template<int N>
__device__ inline void reduce(Count (&values)[N], Count* output, Method method, unsigned subgroup) {
    extern __shared__ Count scratch[];
    const unsigned tid = rank();
    const unsigned threads = size();
    bool leader = true;
    // Shared memory stores scratch as [field][thread]. Consecutive threads access adjacent cells
    // for the same field.
    if (method == Method::shared) {
#pragma unroll
        for (int j = 0; j < N; ++j) scratch[j * threads + tid] = values[j];
        // With five contributions, combine (0, 3) and (1, 4), keeping 2 intact. Three elements
        // enter the next round. Every thread reaches each barrier even after losing its partner.
        __syncthreads();
        for (unsigned live = threads; live > 1; live = execution::next_width(live)) {
            if (tid < live / 2) {
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const unsigned idx = j * threads + tid;
                    scratch[idx] = combine<N>(j, scratch[idx], scratch[idx + execution::next_width(live)]);
                }
            }
            __syncthreads();
        }
        leader = tid == 0;
        if (leader) {
#pragma unroll
            for (int j = 0; j < N; ++j) values[j] = scratch[j * threads];
        }
    } else if (method == Method::shuffle) {
        // __shfl_sync exchanges register values. The mask includes all existing threads in the
        // warp, including those with zero contributions. For 35 threads the final warp uses just
        // the lowest three bits.
        const unsigned lane = tid % 32;
        const unsigned available = threads - (tid - lane);
        const unsigned mask = available >= 32 ? ~0U : (1U << available) - 1;
        const unsigned local = lane % subgroup;
        for (unsigned step = subgroup / 2; step; step /= 2) {
            // If a partner is missing, read the current lane and skip combine. That lane still
            // participates in the same collective instruction.
            const auto src = execution::shuffle_source(lane, available, subgroup, step);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const Count other = __shfl_sync(mask, values[j], int(src));
                if (src != lane) values[j] = combine<N>(j, values[j], other);
            }
        }
        leader = local == 0;
    }
    if (leader) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            // Zero changes neither a sum nor a maximum of nonnegative values. Skipping it avoids
            // unnecessary global updates.
            if (!values[j]) continue;
            if (N == gpu::fidelity_fields && j == 4) atomicMax(output + j, values[j]);
            else atomicAdd(output + j, values[j]);
        }
    }
}

// Run the same four tests as M04. Each thread privately accumulates triples over every group it
// visits. Only this thread writes to values.
__device__ inline void observe_group(Count* values, const Pixel* data, Count width, Count i) {
    gpu::observe_group(values, data, width, width / domain::RsCounts::group_width, i,
        [](Count* triple, unsigned before, unsigned after) {
            triple[0] += after > before;
            triple[1] += after < before;
            triple[2] += after == before;
        });
}

__global__ void rs(Mapping work, const Pixel* data, Count width, Count* counts,
                   Method method, unsigned subgroup) {
    // Each thread keeps twelve counters. Each of four tests (original or inverted, positive or
    // negative mask) has three cells, one per outcome. Reduce integer counts before estimating
    // RS on the host.
    Count values[gpu::rs_fields]{};
    traverse(work, [&](Count i) { observe_group(values, data, width, i); });
    // Each thread has visited zero or more complete horizontal groups of four pixels. Reduce
    // once after all visits. Threads with zero totals participate too.
    reduce(values, counts, method, subgroup);
}

// verify separates selected-bit errors (2 marks an excluded pixel) from deviations from the
// expected image. Against the cover it measures changed pixels, squared error sum and largest
// deviation. The host computes BER, MSE and PSNR.
__global__ void fidelity(Mapping work, const Pixel* cover, const Pixel* decisions,
                         const Pixel* test, Count* counts, Method method, unsigned subgroup) {
    Count values[gpu::fidelity_fields]{};
    traverse(work, [&](Count i) {
        const auto pixel = test[i];
        const Count delta = gpu::distance(pixel, cover[i]);
        values[0] += decisions[i] != 2 && (pixel & 1U) != decisions[i];
        values[1] += pixel != gpu::expected(cover[i], decisions[i]);
        values[2] += delta != 0;
        values[3] += delta * delta;
        values[4] = delta > values[4] ? delta : values[4];
    });
    reduce(values, counts, method, subgroup);
}

} // namespace stegano::compute::optimized
