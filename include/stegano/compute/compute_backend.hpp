#pragma once

#include "stegano/domain/analysis.hpp"
#include "stegano/domain/fixture.hpp"
#include "stegano/execution/batch.hpp"

#include <memory>
#include <string_view>

namespace stegano::compute {

// AnalysisService uses this interface for all backends in notebook section 06c. The backend
// partitions the input and returns counts. The service interprets them and the CLI formats the
// response.
class IComputeBackend {
public:
    virtual ~IComputeBackend() = default;
    virtual std::string_view name() const noexcept = 0;
    // Read the plan for the most recent request. The serial CPU leaves both pointers null, the
    // threaded CPU exposes CpuRun and both CUDA variants expose DeviceRun.
    virtual const execution::DeviceRun* device_run() const noexcept { return nullptr; }
    virtual const execution::CpuRun* cpu_run() const noexcept { return nullptr; }
    // Resolve a candidate with real kernel limits before allocating device buffers.
    // The serial backend has no device launches or transfer workspace.
    virtual void preview(execution::Operation, std::size_t, std::size_t) {}
    // All 256 bins and the RS counts must be available on the host on return. A backend using
    // asynchronous copies must first wait for the device.
    virtual domain::RawAnalysis analyze_raw(const domain::Image& image) = 0;
    // Called after the last sample, never inside the analysis timer.
    virtual void check_tiles(const domain::Image&, const domain::RawAnalysis&, unsigned, unsigned) {}
    // Explicit capability of cuda-optimized. A requested packed transfer
    // must never silently become a sequence of ordinary uploads.
    virtual std::vector<domain::RawAnalysis> analyze_packed(const std::vector<domain::Image>&) {
        throw std::invalid_argument("batched transfers require cuda-optimized");
    }
    virtual domain::Image generate_fixture(const domain::Image& cover,
                                            domain::FixtureConfig config) = 0;
    virtual domain::RawFidelity verify_fixture(const domain::Image& cover, const domain::Image& test,
                                               domain::FixtureConfig config) = 0;
};

std::unique_ptr<IComputeBackend> make_backend(std::string_view name);
std::unique_ptr<IComputeBackend> make_backend(const execution::ExecutionConfig& config);
std::vector<execution::DeviceIdentity> visible_devices();

} // namespace stegano::compute
