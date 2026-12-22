#pragma once

#include "kernels/naive.cuh"
#include "launch_plan.cuh"
#include "stegano/domain/fixture.hpp"

#include <limits>

namespace stegano::compute::gpu::naive_pipeline {

using domain::Image;
using namespace execution;

// M04 owns temporary buffers for one image on the synchronous path. The constructor takes
// element counts. release() reports errors during normal operation. The destructor releases
// remaining resources if a copy or launch throws.
template<class T>
class Buffer {
public:
    explicit Buffer(std::size_t count) {
        if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("invalid CUDA allocation size");
        }
        bytes_ = count * sizeof(T);
        check(cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes_), "cudaMalloc");
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (ptr_) cudaFree(ptr_); }

    T* get() const { return ptr_; }
    void clear() { check(cudaMemset(ptr_, 0, bytes_), "clear device counters"); }
    void upload(const T* src) {
        check(cudaMemcpy(ptr_, src, bytes_, cudaMemcpyHostToDevice), "copy host to device");
    }
    void download(T* dst) const {
        check(cudaMemcpy(dst, ptr_, bytes_, cudaMemcpyDeviceToHost), "copy device to host");
    }
    void release() {
        check(cudaFree(std::exchange(ptr_, nullptr)), "cudaFree");
    }

private:
    T* ptr_{};
    std::size_t bytes_;
};

inline naive::Domain work(const Launch& plan) { return {plan.columns, plan.rows, plan.spatial}; }

// The first check catches launch errors. Synchronization waits for submitted work and exposes
// execution errors. M04 waits after each kernel, including between the histogram and RS kernels.
inline void completed(Kernel kernel) {
    check(cudaGetLastError(), execution::name(kernel));
    check(cudaDeviceSynchronize(), execution::name(kernel));
}

// run.launches follows execution order. The byte estimate supports both benchmark preview and
// the check before allocation. In analyze both kernels read the same image.
inline std::uint64_t prepare(Operation op, const ExecutionConfig& config, DeviceRun& run,
                             std::size_t width, std::size_t height, std::size_t pixels) {
    if (op == Operation::analyze) {
        plan(config, run, Kernel::histogram, naive::histogram, width, height, 1);
        plan(config, run, Kernel::rs, naive::rs, width, height, 1);
        return checked_sum(pixels, sizeof(AnalysisCounters), "analysis allocation");
    }
    if (op == Operation::generate) {
        plan(config, run, Kernel::fixture, naive::fixture, width, height, 1);
        return checked_product(pixels, 3, "trial allocation");
    }
    plan(config, run, Kernel::fidelity, naive::fidelity, width, height, 1);
    return checked_sum(checked_product(pixels, 3, "verification inputs"), sizeof(naive::Fidelity),
                       "verification allocation");
}

// These events bracket just the device-to-host transfer. Collection also reads upload and kernel
// timings recorded in the same stream.
template<class T>
inline void download(Events& events, Timings& timings, const Buffer<T>& buffer, T* destination) {
    events.mark(download_begin);
    buffer.download(destination);
    events.mark(download_end);
    events.collect(timings);
}

inline void analyze(const Image& image, DeviceRun& run, AnalysisCounters& values) {
    const auto& hist = run.launches.front();
    const auto& groups = run.launches.back();
    const auto n = image.pixels().size();
    Events events;
    events.create();
    const auto allocated = Clock::now();
    Buffer<Pixel> pixels(n);
    Buffer<Count> counters(values.size());
    run.timings.allocation_ms = elapsed(allocated);
    events.mark(upload_begin);
    pixels.upload(image.pixels().data());
    events.mark(upload_end);
    // The two kernels write to disjoint regions. Clear all 268 counters before recording the
    // common start event on every call.
    counters.clear();
    events.mark(kernels_begin);
    naive::histogram<<<dimensions(hist.grid), dimensions(hist.block)>>>(
        work(hist), pixels.get(), counters.get());
    // For images narrower than four pixels the histogram ends the interval. Otherwise the RS
    // kernel ends it.
    if (!groups.work_items) events.mark(kernels_end);
    completed(hist.kernel);
    if (groups.work_items) {
        naive::rs<<<dimensions(groups.grid), dimensions(groups.block)>>>(
            work(groups), pixels.get(), image.width(), counters.get() + histogram_bins);
        events.mark(kernels_end);
        completed(groups.kernel);
    }
    download(events, run.timings, counters, values.data());
    counters.release();
    pixels.release();
}

// The CPU generated the decisions before upload. Once the kernel finishes, the same host vector
// can hold the generated image.
inline void generate(const Image& cover, Image::Pixels& bits, DeviceRun& run, Events& events) {
    const auto& launch = run.launches.front();
    const auto n = cover.pixels().size();
    events.create();
    const auto allocated = Clock::now();
    Buffer<Pixel> input(n), decisions(n), output(n);
    run.timings.allocation_ms = elapsed(allocated);
    events.mark(upload_begin);
    input.upload(cover.pixels().data());
    decisions.upload(bits.data());
    events.mark(upload_end);
    events.mark(kernels_begin);
    naive::fixture<<<dimensions(launch.grid), dimensions(launch.block)>>>(
        work(launch), input.get(), decisions.get(), output.get());
    events.mark(kernels_end);
    completed(launch.kernel);
    download(events, run.timings, output, bits.data());
    output.release();
    decisions.release();
    input.release();
}

// Three input planes produce one output record. Compare the observed image with both the
// original and the expected bits.
inline domain::RawFidelity verify(const Image& cover, const Image& test,
                                  const Image::Pixels& bits, DeviceRun& run, Events& events) {
    const auto& launch = run.launches.front();
    const auto n = cover.pixels().size();
    events.create();
    const auto allocated = Clock::now();
    Buffer<Pixel> input(n), decisions(n), observed(n);
    Buffer<naive::Fidelity> counts(1);
    run.timings.allocation_ms = elapsed(allocated);
    events.mark(upload_begin);
    input.upload(cover.pixels().data());
    decisions.upload(bits.data());
    observed.upload(test.pixels().data());
    events.mark(upload_end);
    counts.clear();
    events.mark(kernels_begin);
    naive::fidelity<<<dimensions(launch.grid), dimensions(launch.block)>>>(
        work(launch), input.get(), decisions.get(), observed.get(), counts.get());
    events.mark(kernels_end);
    completed(launch.kernel);
    naive::Fidelity raw{};
    download(events, run.timings, counts, &raw);
    counts.release();
    observed.release();
    decisions.release();
    input.release();
    return {raw.bit_errors, raw.unexpected, raw.changed, raw.squared_error, raw.maximum};
}

} // namespace stegano::compute::gpu::naive_pipeline
