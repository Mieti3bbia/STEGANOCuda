#pragma once

#include "stegano/domain/analysis.hpp"
#include "stegano/domain/fixture.hpp"
#include "stegano/execution/config.hpp"

#include <memory>
#include <string_view>

namespace stegano::compute {

class IComputeBackend {
public:
    virtual ~IComputeBackend() = default;
    virtual std::string_view name() const noexcept = 0;
    virtual const execution::DeviceRun* device_run() const noexcept { return nullptr; }
    // Synchronous boundary. Counts are complete and available on the host.
    virtual domain::RawAnalysis analyze_raw(const domain::Image& image) = 0;
    virtual domain::Image generate_fixture(const domain::Image& cover,
                                            domain::FixtureConfig config) = 0;
    virtual domain::RawFidelity verify_fixture(const domain::Image& cover, const domain::Image& test,
                                               domain::FixtureConfig config) = 0;
};

std::unique_ptr<IComputeBackend> make_backend(std::string_view name);
std::unique_ptr<IComputeBackend> make_backend(const execution::ExecutionConfig& config);

} // namespace stegano::compute
