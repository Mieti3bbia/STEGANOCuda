#pragma once

#include <cuda_runtime.h>
#include "stegano/execution/config.hpp"

#include <array>
#include <chrono>
#include <memory>
#include <utility>

namespace stegano::compute::gpu {

// Shared by the naive and optimized analysis paths. The GPU returns only
// integer counts. The CPU interprets the 256 bins and the four RS triples
// (regular, singular, unchanged for each mask and inversion).
inline constexpr unsigned histogram_bins = 256;
inline constexpr unsigned rs_fields = 4 * 3;
using AnalysisCounters = std::array<unsigned long long, histogram_bins + rs_fields>;

using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline void check(cudaError_t code, const char* action) {
    if (code != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(code));
    }
}

// These are per-stream intervals, never added together to infer wall time.
enum Point { upload_begin, upload_end, kernels_begin, kernels_end, download_begin, download_end, histogram_end };
class Events {
public:
    Events() = default;
    Events(const Events&) = delete;
    Events& operator=(const Events&) = delete;
    ~Events() {
        for (auto e : events_) if (e) cudaEventDestroy(e);
    }
    void create() {
        for (unsigned i = 0; i < histogram_end; ++i)
            if (!events_[i]) check(cudaEventCreate(&events_[i]), "create timing event");
    }
    void split_kernels() {
        if (!events_[histogram_end]) check(cudaEventCreate(&events_[histogram_end]), "create histogram event");
    }
    void mark(Point index, cudaStream_t stream = nullptr) {
        check(cudaEventRecord(events_[index], stream), "record timing event");
    }
    void wait(Point index) const {
        check(cudaEventSynchronize(events_[index]), "complete CUDA phase");
    }
    double kernel_duration() const {
        wait(kernels_end);
        return duration(kernels_begin, kernels_end);
    }
    void collect_tiles(execution::Timings& timing, bool has_rs) const {
        collect(timing);
        timing.histogram_ms = has_rs ? duration(kernels_begin, histogram_end) : timing.kernels_ms;
        if (has_rs) timing.rs_ms = duration(histogram_end, kernels_end);
    }
    void collect(execution::Timings& timing) const {
        wait(download_end);
        timing.upload_ms += duration(upload_begin, upload_end);
        timing.kernels_ms += duration(kernels_begin, kernels_end);
        timing.download_ms += duration(download_begin, download_end);
    }

private:
    std::array<cudaEvent_t, histogram_end + 1> events_{};
    double duration(Point first, Point last) const {
        float ms{};
        check(cudaEventElapsedTime(&ms, events_[first], events_[last]), "read CUDA timing");
        return ms;
    }
};

// One aligned device slab and, optionally, one page-locked staging slab
// per stream. The stream never changes devices over the slot lifetime.
struct Slot {
    cudaStream_t stream{};
    Events events;
    unsigned char* device{};
    unsigned char* pinned{};
    AnalysisCounters counters{};
    std::size_t device_capacity{}, pinned_capacity{};

    Slot() = default;
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    ~Slot() {
        // Failure cleanup also fences any queued access to staging memory.
        if (device) cudaStreamSynchronize(stream);
        if (device) cudaFree(device);
        if (pinned) cudaFreeHost(pinned);
        if (stream) cudaStreamDestroy(stream);
    }

    void allocate(std::size_t bytes, std::size_t host, bool async) {
        if (async) check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        events.create();
        // One global allocation per stream holds the entire band. The
        // per-block shared memory is requested separately at kernel launch.
        check(cudaMalloc(reinterpret_cast<void**>(&device), bytes), "allocate stream workspace");
        device_capacity = bytes;
        if (host) {
            check(cudaMallocHost(reinterpret_cast<void**>(&pinned), host), "allocate pinned staging");
            pinned_capacity = host;
        }
    }

    void release() {
        check(cudaFree(std::exchange(device, nullptr)), "release device workspace");
        if (pinned) check(cudaFreeHost(std::exchange(pinned, nullptr)), "release pinned staging");
        if (stream) check(cudaStreamDestroy(std::exchange(stream, nullptr)), "release stream");
    }
};

class Workspace {
public:
    explicit Workspace(int ordinal) : ordinal_(ordinal) {}
    ~Workspace() {
        if (!slots_.empty()) cudaSetDevice(ordinal_);
    }
    Slot& operator[](std::size_t i) { return *slots_.at(i); }

    void prepare(execution::DeviceRun& run, std::uint64_t bytes, std::uint64_t host) {
        using namespace execution;
        const auto start = Clock::now();
        const auto streams = run.memory.streams;
        run.allocation_bytes = checked_product(bytes, streams, "device workspace");
        run.staging_bytes = checked_product(host, streams, "pinned staging");
        if (run.allocation_bytes > SIZE_MAX || run.staging_bytes > SIZE_MAX) {
            throw InvalidLaunch("workspace exceeds size_t");
        }
        // All slots have the same capacity. Release smaller slabs before
        // measuring free memory so growing a workspace needs no double budget.
        if (!slots_.empty() && (slots_.size() != streams || slots_[0]->device_capacity < bytes ||
                               slots_[0]->pinned_capacity < host)) release();
        std::size_t free{}, total{};
        check(cudaMemGetInfo(&free, &total), "workspace memory budget");
        run.free_memory = free;
        run.total_memory = total;
        // Reuse is possible only across calls on this backend instance.
        // Starting another CLI process always starts with an empty workspace.
        run.reused_slots = slots_.size();
        if (slots_.empty()) {
            if (run.allocation_bytes > free) {
                throw std::runtime_error("CUDA workspace needs " + std::to_string(run.allocation_bytes) +
                                         " bytes, available " + std::to_string(free));
            }
            for (unsigned i = 0; i < streams; ++i) {
                slots_.push_back(std::make_unique<Slot>());
                slots_.back()->allocate(static_cast<std::size_t>(bytes), static_cast<std::size_t>(host),
                                        run.memory.asynchronous);
            }
        }
        run.reserved_bytes = checked_product(slots_[0]->device_capacity, streams, "reserved bytes");
        run.timings.allocation_ms = elapsed(start);
    }

    void release() {
        for (auto& s : slots_) s->release();
        slots_.clear();
    }
    void discard() noexcept { slots_.clear(); }

private:
    int ordinal_;
    std::vector<std::unique_ptr<Slot>> slots_;
};

} // namespace stegano::compute::gpu
