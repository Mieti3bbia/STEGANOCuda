#pragma once

#include "naive.cuh"

namespace stegano::compute::optimized {

using naive::Count;
using naive::Pixel;
using execution::Mapping;

// Linear thread number inside this block, used for cooperative operations.
// For a 16 x 16 block, threads (0,0) through (15,1) form the first warp.
__device__ inline unsigned rank() { return threadIdx.y * blockDim.x + threadIdx.x; }
__device__ inline unsigned size() { return blockDim.x * blockDim.y; }

template<class Visit>
__device__ inline void traverse(Mapping work, Visit fn) {
    // CUDA supplies four coordinate pairs. Mapping::visit uses the first
    // two to select this block's tiles and the last two to assign items.
    // See include/stegano/execution/traversal.hpp for the two loops.
    work.visit(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y,
               threadIdx.x, threadIdx.y, blockDim.x, blockDim.y, fn);
}

// Compress consecutive equal bins in the per-thread visit order.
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

__global__ void warp_histogram(Mapping work, const Pixel* data, Count* bins, unsigned subgroup) {
    const unsigned lane = rank() % 32;
    traverse(work, [&](Count i) {
        const unsigned bin = data[i];
        const unsigned key = (lane / subgroup) * 256 + bin;
        // Only the lanes currently holding a sample participate. A split
        // group simply emits more atomics, still one contribution per lane.
        const unsigned mask = __activemask();
#if __CUDA_ARCH__ >= 700
        const unsigned peers = __match_any_sync(mask, key);
#else
        unsigned remaining = mask, peers = 0;
        while (remaining) {
            const unsigned selected = __shfl_sync(mask, key, __ffs(remaining) - 1);
            const unsigned same = __ballot_sync(mask, selected == key);
            if (selected == key) peers = same;
            remaining &= ~same;
        }
#endif
        if (lane == unsigned(__ffs(peers) - 1)) atomicAdd(bins + bin, Count(__popc(peers)));
    });
}

__global__ void shared_histogram(Mapping work, const Pixel* data, Count* bins, Count* partials,
                                 unsigned replicas, unsigned pitch) {
    extern __shared__ Count hist[];
    const unsigned tid = rank();
    // All threads cooperate to clear the block's replicas, even when the
    // tile only partly overlaps the image. No early return before a barrier.
    for (unsigned i = tid; i < replicas * pitch; i += size()) hist[i] = 0;
    __syncthreads();
    // pitch includes padding. A pixel value still selects one of 256 bins.
    Count* local = hist + (tid % replicas) * pitch;
    traverse(work, [&](Count i) { atomicAdd(local + data[i], 1ULL); });
    __syncthreads();

    // After counting, divide the bins among the threads. Each bin gets one
    // writer per block, either into a private row or via a global atomic.
    const Count block = Count(blockIdx.y) * gridDim.x + blockIdx.x;
    for (unsigned bin = tid; bin < 256; bin += size()) {
        Count total = 0;
        for (unsigned r = 0; r < replicas; ++r) total += hist[r * pitch + bin];
        if (partials) partials[block * 256 + bin] = total;
        else if (total) atomicAdd(bins + bin, total);
    }
}

// One owner per output bin. Neighbouring lanes read consecutive counters.
__global__ void merge(const Count* partials, Count blocks, Count* bins) {
    const Count stride = Count(gridDim.x) * blockDim.x;
    for (Count bin = Count(blockIdx.x) * blockDim.x + threadIdx.x; bin < 256; bin += stride) {
        Count total = 0;
        for (Count b = 0; b < blocks; ++b) total += partials[b * 256 + bin];
        bins[bin] = total;
    }
}

__global__ void fixture(Mapping work, const Pixel* cover, const Pixel* decisions, Pixel* output) {
    traverse(work, [&](Count i) { output[i] = naive::expected(cover[i], decisions[i]); });
}

// RS reduces 12 sums. Fidelity reduces four sums followed by a maximum.
template<int N>
__device__ inline Count combine(int field, Count a, Count b) {
    return N == 5 && field == 4 ? (a > b ? a : b) : a + b;
}

enum class Method { thread, shuffle, shared };

template<int N>
__device__ inline void reduce(Count (&values)[N], Count* output, Method method, unsigned subgroup) {
    extern __shared__ Count scratch[];
    const unsigned tid = rank();
    const unsigned threads = size();
    bool leader = true;
    if (method == Method::shared) {
#pragma unroll
        for (int j = 0; j < N; ++j) scratch[j * threads + tid] = values[j];
        // Every thread reaches each barrier. An odd last item survives in
        // the lower half, which becomes the input to the next round.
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
        // All block threads, including idle ones, reach this point. Use
        // their exact physical membership, even in the final partial warp.
        const unsigned lane = tid % 32;
        const unsigned available = threads - (tid - lane);
        const unsigned mask = available >= 32 ? ~0U : (1U << available) - 1;
        const unsigned local = lane % subgroup;
        for (unsigned step = subgroup / 2; step; step /= 2) {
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
            if (!values[j]) continue;
            if (N == 5 && j == 4) atomicMax(output + j, values[j]);
            else atomicAdd(output + j, values[j]);
        }
    }
}

__device__ inline void classify(Count* counts, unsigned before, unsigned after) {
    counts[0] += after > before;
    counts[1] += after < before;
    counts[2] += after == before;
}

__device__ inline void observe(Count* counts, int a, int b, int c, int d) {
    const int db = (b & 1) ? -1 : 1;
    const int dc = (c & 1) ? -1 : 1;
    const auto base = naive::variation(a, b, c, d);
    classify(counts, base, naive::variation(a, b + db, c + dc, d));
    classify(counts + 3, base, naive::variation(a, b - db, c - dc, d));
}

__global__ void rs(Mapping work, const Pixel* data, Count width, Count* counts,
                   Method method, unsigned subgroup) {
    Count values[12]{};
    const Count groups = width / 4;
    traverse(work, [&](Count i) {
        // i counts groups, not bytes. Convert back to a full image row,
        // skipping trailing pixels before starting the next group row.
        const auto* v = data + (i / groups) * width + (i % groups) * 4;
        observe(values, v[0], v[1], v[2], v[3]);
        observe(values + 6, v[0] ^ 1, v[1] ^ 1, v[2] ^ 1, v[3] ^ 1);
    });
    // A thread can visit zero, one or several groups. Reduce only after
    // every thread has finished its local counts, including idle threads.
    reduce(values, counts, method, subgroup);
}

__global__ void fidelity(Mapping work, const Pixel* cover, const Pixel* decisions,
                         const Pixel* test, Count* counts, Method method, unsigned subgroup) {
    Count values[5]{};
    traverse(work, [&](Count i) {
        const auto pixel = test[i];
        const Count delta = naive::distance(pixel, cover[i]);
        values[0] += decisions[i] != 2 && (pixel & 1U) != decisions[i];
        values[1] += pixel != naive::expected(cover[i], decisions[i]);
        values[2] += delta != 0;
        values[3] += delta * delta;
        values[4] = delta > values[4] ? delta : values[4];
    });
    reduce(values, counts, method, subgroup);
}

} // namespace stegano::compute::optimized
