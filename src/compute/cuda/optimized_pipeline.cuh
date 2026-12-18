#pragma once

#include "kernels/optimized.cuh"
#include "workspace.cuh"

#include <algorithm>
#include <climits>
#include <cstring>

namespace stegano::compute::gpu {

using namespace execution;
using naive::Count;
using naive::Pixel;

struct Job {
    Operation op;
    std::size_t width, height;
    const Pixel* cover;
    Pixel* decisions{}; // Generation reuses each consumed slice for the result.
    const Pixel* test{};
};

inline dim3 dimensions(Shape s) { return dim3(s.x, s.y, s.z); }

template<class Function>
Launch plan(const ExecutionConfig& config, DeviceRun& run, Kernel id, Function fn,
            std::uint64_t width, std::uint64_t rows, std::uint64_t instances) {
    cudaFuncAttributes attrs{};
    check(cudaFuncGetAttributes(&attrs, fn), name(id));
    const auto requested = config.tuning.at(static_cast<std::size_t>(id)).requested_bytes;
    if (requested > static_cast<unsigned>(attrs.maxDynamicSharedSizeBytes)) {
        const auto cap = std::max(run.limits.shared_bytes, run.limits.optin_shared_bytes);
        if (requested > INT_MAX || requested > cap || attrs.sharedSizeBytes > cap - requested) {
            throw InvalidLaunch(std::string(name(id)) + " shared memory request exceeds device limit " +
                                std::to_string(cap) + " bytes including static storage");
        }
        const auto status = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(requested));
        if (status != cudaSuccess) {
            throw InvalidLaunch(std::string(name(id)) + " shared memory opt-in: " + cudaGetErrorString(status));
        }
        check(cudaFuncGetAttributes(&attrs, fn), "verify shared memory opt-in");
    }
    const KernelLimits limits{unsigned(attrs.maxThreadsPerBlock), unsigned(attrs.numRegs),
                              attrs.sharedSizeBytes, unsigned(attrs.maxDynamicSharedSizeBytes)};
    auto p = resolve(config, id, width, rows, run.limits, limits,
        [fn](unsigned threads, std::uint64_t dynamic) {
            int active{};
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, int(threads),
                  static_cast<std::size_t>(dynamic)), "query resident blocks");
            return static_cast<unsigned>(active);
        });
    p.instances = instances;
    run.launches.push_back(p);
    return p;
}

// A partition has at most two heights. Resolve and validate both before
// allocating resources or dispatching any work.
struct BandPlan {
    std::size_t pixels{};
    std::size_t inputs{}, output{}, partial{}; // Bytes in the three device regions.
    std::vector<Launch> stages;
};

inline BandPlan prepare_band(const Job& job, const ExecutionConfig& config, DeviceRun& run,
                             std::uint64_t rows, std::uint64_t instances) {
    BandPlan b;
    if (!instances) return b;
    const auto add = [&](Kernel k, auto fn) {
        b.stages.push_back(plan(config, run, k, fn, job.width, rows, instances));
    };
    const auto n = checked_product(rows, job.width, "chunk pixels");
    b.pixels = static_cast<std::size_t>(n);
    // All planes contain one byte per pixel. Analysis reads only the
    // image. Generation also reads decisions. Verification adds a test image.
    const auto planes = job.op == Operation::analyze ? 1U : job.op == Operation::generate ? 2U : 3U;
    const auto inputs = checked_product(n, planes, "chunk inputs");
    if (inputs > SIZE_MAX) throw InvalidLaunch("chunk inputs exceed size_t");
    b.inputs = static_cast<std::size_t>(inputs);
    if (job.op == Operation::analyze) {
        b.output = (histogram_bins + rs_fields) * sizeof(Count);
        const auto strategy = config.tuning.at(static_cast<std::size_t>(Kernel::histogram)).aggregation;
        if (strategy == Aggregation::global) add(Kernel::histogram, optimized::global_histogram);
        else if (strategy == Aggregation::warp) add(Kernel::histogram, optimized::warp_histogram);
        else add(Kernel::histogram, optimized::shared_histogram);
        // Only partial aggregation writes a dense histogram per block.
        // Merge those rows before downloading the single final histogram.
        if (strategy == Aggregation::partial) {
            if (b.stages.front().partial_bytes > SIZE_MAX) throw InvalidLaunch("histogram partials exceed size_t");
            b.partial = static_cast<std::size_t>(b.stages.front().partial_bytes);
            b.stages.push_back(plan(config, run, Kernel::merge, optimized::merge, histogram_bins, 1, instances));
        }
        add(Kernel::rs, optimized::rs);
    } else if (job.op == Operation::generate) {
        b.output = b.pixels;
        add(Kernel::fixture, optimized::fixture);
    } else {
        b.output = 5 * sizeof(Count);
        add(Kernel::fidelity, optimized::fidelity);
    }
    return b;
}

inline optimized::Method method(Reduction reduction) {
    if (reduction == Reduction::shared) return optimized::Method::shared;
    if (reduction == Reduction::shuffle) return optimized::Method::shuffle;
    return optimized::Method::thread;
}

// The device slab starts with aligned output counters, followed by any
// dense partials, then byte planes. A fixture has only byte planes.
struct Chunk {
    const Job& job;
    const BandPlan& band;
    Slot& slot;
    std::size_t offset; // First pixel of this band in each host image.

    Pixel* input() const { return slot.device + band.output + band.partial; }
    void* destination() const {
        return job.op == Operation::generate ? static_cast<void*>(job.decisions + offset) :
                                               static_cast<void*>(slot.counters.data());
    }

    void upload() const {
        const Pixel* sources[]{job.cover, job.decisions, job.test};
        const auto n = band.pixels;
        if (slot.pinned) {
            for (std::size_t i = 0; i < band.inputs; i += n) {
                std::memcpy(slot.pinned + band.output + i, sources[i / n] + offset, n);
            }
        }
        slot.events.mark(upload_begin, slot.stream);
        if (slot.stream) {
            check(cudaMemcpyAsync(input(), slot.pinned + band.output, band.inputs,
                                  cudaMemcpyHostToDevice, slot.stream), "async upload");
        } else if (slot.pinned) {
            check(cudaMemcpy(input(), slot.pinned + band.output, band.inputs,
                             cudaMemcpyHostToDevice), "pinned upload");
        } else {
            for (std::size_t i = 0; i < band.inputs; i += n) {
                check(cudaMemcpy(input() + i, sources[i / n] + offset, n,
                                 cudaMemcpyHostToDevice), "pageable upload");
            }
        }
        slot.events.mark(upload_end, slot.stream);
    }

    // One entry per kernel, in stream order. The plan already describes
    // both the launch geometry and the logical work assigned to the threads.
    // Row bands and packed batches share this dispatch. Packed inputs and
    // output counters use independent offsets within the workspace.
    void launch(const Launch& p, Pixel* output, Pixel* pixels, Count* partials) const {
        const auto stream = slot.stream;
        auto* counts = reinterpret_cast<Count*>(output);
        const auto n = band.pixels;
        const auto grid = dimensions(p.grid);
        const auto block = dimensions(p.block);
        const auto bytes = static_cast<std::size_t>(p.dynamic_bytes);
        const auto& t = p.tuning;
        const auto& work = p.mapping;
        switch (p.kernel) {
        case Kernel::histogram:
            if (t.aggregation == Aggregation::global) {
                optimized::global_histogram<<<grid, block, 0, stream>>>(work, pixels, counts);
            } else if (t.aggregation == Aggregation::warp) {
                optimized::warp_histogram<<<grid, block, 0, stream>>>(work, pixels, counts, t.subgroup);
            } else {
                optimized::shared_histogram<<<grid, block, bytes, stream>>>(
                    work, pixels, counts, partials, t.replicas, histogram_bins + t.padding);
            }
            break;
        case Kernel::merge:
            optimized::merge<<<grid, block, 0, stream>>>(partials, band.stages.front().blocks, counts);
            break;
        case Kernel::rs:
            optimized::rs<<<grid, block, bytes, stream>>>(work, pixels, job.width, counts + histogram_bins,
                                                        method(t.reduction), t.subgroup);
            break;
        case Kernel::fixture:
            optimized::fixture<<<grid, block, 0, stream>>>(work, pixels, pixels + n, output);
            break;
        case Kernel::fidelity:
            optimized::fidelity<<<grid, block, bytes, stream>>>(work, pixels, pixels + n, pixels + 2*n,
                                                               counts, method(t.reduction), t.subgroup);
            break;
        }
        check(cudaGetLastError(), name(p.kernel));
    }

    void compute() const {
        const auto stream = slot.stream;
        // A generated image overwrites every output byte. The other
        // operations accumulate into counters that must start at zero.
        if (job.op != Operation::generate) {
            check(cudaMemsetAsync(slot.device, 0, band.output, stream), "clear band counters");
        }
        slot.events.mark(kernels_begin, stream);
        auto* partials = band.partial ? reinterpret_cast<Count*>(slot.device + band.output) : nullptr;
        for (const auto& stage : band.stages) {
            if (stage.work_items) launch(stage, slot.device, input(), partials);
        }
        slot.events.mark(kernels_end, stream);
    }

    void download() const {
        slot.events.mark(download_begin, slot.stream);
        if (slot.stream) {
            check(cudaMemcpyAsync(slot.pinned, slot.device, band.output, cudaMemcpyDeviceToHost,
                                  slot.stream), "async download");
        } else {
            check(cudaMemcpy(slot.pinned ? slot.pinned : destination(), slot.device, band.output,
                             cudaMemcpyDeviceToHost), "download");
        }
        slot.events.mark(download_end, slot.stream);
    }

    // Wait for this slot's download before reading its host buffer. Each
    // band contributes sums except the last fidelity field (maximum error).
    void finish(AnalysisCounters& total, Timings& timings) const {
        slot.events.collect(timings);
        if (slot.pinned) std::memcpy(destination(), slot.pinned, band.output);
        if (job.op == Operation::generate) return;
        for (std::size_t i = 0; i < band.output / sizeof(Count); ++i) {
            const auto v = slot.counters[i];
            if (job.op == Operation::verify && i == 4) total[i] = std::max(total[i], v);
            else total[i] = checked_sum(total[i], v, "row band counters");
        }
    }
};

// A wave contains at most one band per stream. Stream order always protects
// a band's upload -> kernels -> download dependency. With overlap disabled,
// also wait for every stream at the two boundaries between phases.
inline void process_wave(const std::vector<Chunk>& wave, bool overlap,
                         AnalysisCounters& total, Timings& timings) {
    const bool wait_between_phases = !overlap && wave.size() > 1;
    for (const auto& chunk : wave) chunk.upload();
    if (wait_between_phases) {
        for (const auto& chunk : wave) chunk.slot.events.wait(upload_end);
    }
    for (const auto& chunk : wave) chunk.compute();
    if (wait_between_phases) {
        for (const auto& chunk : wave) chunk.slot.events.wait(kernels_end);
    }
    for (const auto& chunk : wave) chunk.download();
    for (const auto& chunk : wave) chunk.finish(total, timings);
}

// The benchmark preflight and the real execution share the exact same
// partition, launch validation and per-stream workspace calculation.
struct PipelinePlan {
    Bands bands;
    BandPlan full, tail;
    std::uint64_t device_bytes{}, pinned_bytes{};
};

inline PipelinePlan prepare_pipeline(const Job& job, const ExecutionConfig& config, DeviceRun& run) {
    const auto& m = config.memory;
    run.memory = m;
    const auto bands = partition(job.height, m, run.limits.copy_engines);
    run.chunks = bands.count;
    auto full = prepare_band(job, config, run, bands.rows, bands.long_count);
    auto tail = prepare_band(job, config, run, bands.short_rows, bands.count - bands.long_count);
    // Grid extents are monotonic in row count for a fixed policy.
    const auto data_bytes = checked_sum(full.inputs, full.output, "staging bytes");
    const auto bytes = checked_sum(data_bytes, full.partial, "device slab");
    return {bands, std::move(full), std::move(tail), bytes, m.pinned ? data_bytes : 0};
}

inline AnalysisCounters execute(const Job& job, const ExecutionConfig& config,
                                DeviceRun& run, Workspace& workspace) try {
    const auto& m = config.memory;
    const auto pipeline = prepare_pipeline(job, config, run);
    const auto& bands = pipeline.bands;
    const auto& full = pipeline.full;
    const auto& tail = pipeline.tail;
    workspace.prepare(run, pipeline.device_bytes, pipeline.pinned_bytes);

    AnalysisCounters total{};
    std::vector<Chunk> wave;
    wave.reserve(m.streams);
    std::size_t offset = 0;
    // process_wave waits for all results before we assign the next set of
    // bands to the same slots. Offsets always advance in whole image rows.
    for (std::uint64_t i = 0; i < bands.count;) {
        wave.clear();
        while (i < bands.count && wave.size() < m.streams) {
            const auto& band = i < bands.long_count ? full : tail;
            wave.push_back({job, band, workspace[wave.size()], offset});
            offset += band.pixels;
            ++i;
        }
        process_wave(wave, m.overlap, total, run.timings);
    }
    if (!m.reuse) workspace.release();
    return total;
} catch (...) {
    workspace.discard();
    throw;
}

// One upload and one download per group, even for mixed image dimensions.
// All counters come first, followed by one reusable aligned scratch region,
// then packed byte rasters. Sequential launches in one stream allow the
// images to share scratch without sharing a histogram or crossing a row.
inline std::vector<AnalysisCounters> execute_packed(const std::vector<Job>& jobs,
        const ExecutionConfig& config, DeviceRun& run, Workspace& workspace) try {
    run.memory = config.memory;
    run.chunks = jobs.size();
    std::vector<BandPlan> plans;
    std::uint64_t inputs{}, scratch{};
    for (const auto& job : jobs) {
        plans.push_back(prepare_band(job, config, run, job.height, 1));
        inputs = checked_sum(inputs, plans.back().pixels, "packed inputs");
        scratch = std::max<std::uint64_t>(scratch, plans.back().partial);
    }
    const auto outputs = checked_product(jobs.size(), sizeof(AnalysisCounters), "packed counters");
    const auto staging = checked_sum(outputs, inputs, "packed staging");
    workspace.prepare(run, checked_sum(staging, scratch, "packed allocation"),
                      run.memory.pinned ? staging : 0);
    auto& slot = workspace[0];
    std::vector<Pixel> pageable;
    if (!slot.pinned) pageable.resize(static_cast<std::size_t>(inputs));
    auto* host = slot.pinned ? slot.pinned + outputs : pageable.data();
    auto* pixels = slot.device + outputs + scratch;
    auto* partials = scratch ? reinterpret_cast<Count*>(slot.device + outputs) : nullptr;
    std::vector<AnalysisCounters> counters(jobs.size());
    std::size_t offset = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        std::memcpy(host + offset, jobs[i].cover, plans[i].pixels);
        offset += plans[i].pixels;
    }
    slot.events.mark(upload_begin);
    check(cudaMemcpy(pixels, host, static_cast<std::size_t>(inputs), cudaMemcpyHostToDevice), "packed upload");
    slot.events.mark(upload_end);
    check(cudaMemset(slot.device, 0, static_cast<std::size_t>(outputs)), "clear packed counters");
    slot.events.mark(kernels_begin);
    offset = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const Chunk chunk{jobs[i], plans[i], slot, 0};
        for (const auto& stage : plans[i].stages) {
            if (stage.work_items) {
                chunk.launch(stage, slot.device + i * sizeof(AnalysisCounters), pixels + offset, partials);
            }
        }
        offset += plans[i].pixels;
    }
    slot.events.mark(kernels_end);
    slot.events.mark(download_begin);
    void* destination = slot.pinned ? static_cast<void*>(slot.pinned) : static_cast<void*>(counters.data());
    check(cudaMemcpy(destination, slot.device, static_cast<std::size_t>(outputs), cudaMemcpyDeviceToHost),
          "packed download");
    slot.events.mark(download_end);
    slot.events.collect(run.timings);
    if (slot.pinned) std::memcpy(counters.data(), slot.pinned, static_cast<std::size_t>(outputs));
    if (!run.memory.reuse) workspace.release();
    return counters;
} catch (...) {
    workspace.discard();
    throw;
}

} // namespace stegano::compute::gpu
