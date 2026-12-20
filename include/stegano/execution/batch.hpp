#pragma once

#include "stegano/execution/config.hpp"

namespace stegano::execution {

// Runtime ordinals are local to the current process. The registry is indexed
// by visible ordinal, and must also identify the physical device behind it.
struct DeviceIdentity {
    std::string uuid;
    std::string pci_bus_id;
    bool available{true};
};

struct WorkerPlan {
    ExecutionConfig config;
    std::optional<DeviceIdentity> device; // Absent for CPU workers.
    Options settings;
    std::vector<std::size_t> jobs;
    bool batched{};
};

struct BatchPlan {
    std::string schedule;
    std::size_t image_count{}, batch_size{};
    std::vector<WorkerPlan> workers;

    bool threaded() const { return !workers.empty() && workers.front().config.backend == "cpu-threaded"; }
};

// Planning uses plain values so partitioning never requires a CUDA context.
BatchPlan plan_batch(Options flags, std::size_t image_count, const std::vector<DeviceIdentity>& visible);

} // namespace stegano::execution
