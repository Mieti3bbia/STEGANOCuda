#pragma once

#include "stegano/application/batch_executor.hpp"
#include "stegano/execution/performance.hpp"

namespace stegano::application {

struct WorkerSample {
    double wall_ms{};
    execution::Timings intervals;
    double capacity_wait_ms{};
    std::uint64_t pixels{};
    std::vector<std::size_t> claimed;
};

struct BatchSample {
    double cpu_ms{}, pipeline_ms{}, dispatch_ms{};
    std::optional<double> one_gpu_ms;
    std::optional<double> one_worker_ms;
    std::size_t peak_raster_bytes{};
    std::vector<WorkerSample> workers;
};

struct BatchMeasurement {
    std::vector<BatchSample> samples;
    std::string report;
};

// The first device is a valid scaling baseline only for comparable policies.
bool has_scaling_baseline(const execution::BatchPlan& plan);

// Pipeline time includes I/O, dispatch, analysis and report serialization.
// Agreement is checked after timing each pair, including the warmups.
BatchMeasurement benchmark_batch(const execution::BatchPlan& plan, const std::vector<ImageJob>& jobs,
                                 const execution::Performance& policy);

} // namespace stegano::application
