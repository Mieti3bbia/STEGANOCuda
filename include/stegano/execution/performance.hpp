#pragma once

#include "stegano/execution/config.hpp"

namespace stegano::execution {

// Host wall times in milliseconds, in acquisition order. Keep the samples
// so that a reported speedup can be reconstructed from the execution JSON.
struct WallTimes {
    std::vector<double> samples;
    std::optional<double> median, iqr;
};

struct Performance {
    unsigned warmup{1}, repetitions{10};
    WallTimes cpu, cuda;
    std::optional<double> speedup;
    // Keep the unthreaded oracle separate from a matched one-worker run.
    unsigned cpu_threads{};
    WallTimes threaded, one_worker;
    std::optional<double> strong_scaling_speedup, parallel_efficiency;
    struct StageSample {
        double wall_ms{};
        std::vector<CpuWorker> workers;
    };
    std::vector<std::vector<StageSample>> cpu_stages;
    // Sweeps retain each completed CUDA interval, in the same order as cuda.samples.
    bool capture_device_times{};
    std::vector<Timings> device_times;

    void validate() const;
    void summarize();
};

// Logical items assigned by one launch. Neither metric measures GPU occupancy.
struct WorkDistribution {
    std::uint64_t threads_with_work{}, max_items_per_thread{};
    std::optional<double> thread_efficiency, load_balance_efficiency;
};

WorkDistribution work_distribution(const Launch& plan);

} // namespace stegano::execution
