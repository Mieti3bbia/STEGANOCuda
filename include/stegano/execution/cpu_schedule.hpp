#pragma once

#include <cstddef>
#include <functional>
#include <string_view>
#include <utility>
#include <vector>

namespace stegano::execution {

struct CpuConfig {
    static constexpr unsigned max_threads = 256;
    unsigned threads{2};
    std::size_t chunk_size{4096};
    bool dynamic{};

    const char* schedule() const { return dynamic ? "dynamic" : "static"; }
    void validate() const;
    std::size_t chunks(std::size_t items) const;
    // Half-open item interval for a static worker, including any clipped tail.
    std::pair<std::size_t, std::size_t> range(std::size_t items, std::size_t worker) const;
};

struct CpuWorker {
    std::size_t chunks{}, items{};
    double wall_ms{}, finish_gap_ms{};
};

struct CpuStage {
    // Limit trace memory even for a chunk size of one pixel. Batch job IDs
    // are already recorded in full by the batch executor.
    static constexpr std::size_t trace_limit = 4096;
    std::string_view name, unit;
    std::size_t items{}, chunks{};
    std::vector<unsigned> owners;
    std::vector<CpuWorker> workers;
    double wall_ms{};
};

struct CpuRun {
    CpuConfig config;
    std::vector<CpuStage> stages;
    std::size_t local_bytes{}, decision_bytes{};
    double wall_ms{};
};

// The callback owns [begin,end) exclusively. It may update only its own
// worker's partials and disjoint output elements. The return implies join.
using CpuTask = std::function<void(unsigned worker, std::size_t begin, std::size_t end)>;
CpuStage run_cpu_stage(const CpuConfig& config, std::size_t items, std::string_view name,
                       std::string_view unit, const CpuTask& task);

} // namespace stegano::execution
