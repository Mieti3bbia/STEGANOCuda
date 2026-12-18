#pragma once

#include "stegano/domain/analysis.hpp"
#include "stegano/domain/matrix.hpp"
#include "stegano/execution/batch.hpp"

namespace stegano::application {

// An image ID is its position in this collection. Only descriptors and
// results persist across the run. Decoded rasters live inside a worker.
struct ImageJob {
    std::string source;
    std::optional<domain::MatrixConfig> matrix;

    static std::vector<ImageJob> synthetic(domain::MatrixConfig config, std::size_t count);
    static std::vector<ImageJob> files(const std::string& path, bool directory);
};

struct JobResult {
    std::size_t worker{};
    std::string status{"pending"}, error;
    std::optional<std::uint64_t> raster;
    std::optional<domain::AnalysisResult> analysis;
};

struct Transfer {
    std::vector<std::size_t> ids;
    execution::DeviceRun run; // Shared timing scope when images travel together.
};

struct WorkerResult {
    std::vector<std::size_t> completed;
    std::vector<Transfer> transfers;
    std::string error;
    double wall_ms{};
};

struct BatchResult {
    std::vector<JobResult> jobs;
    std::vector<WorkerResult> workers;
    std::size_t succeeded{}, peak_in_flight{};
    double wall_ms{};
    bool ok() const;
};

class BatchExecutor {
public:
    static BatchResult run(const execution::BatchPlan& plan, const std::vector<ImageJob>& jobs);
};

} // namespace stegano::application
