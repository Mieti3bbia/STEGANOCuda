#pragma once

#include "stegano/compute/compute_backend.hpp"

namespace stegano::compute {

class CpuSerialBackend final : public IComputeBackend {
public:
    std::string_view name() const noexcept override { return "cpu-serial"; }
    domain::RawAnalysis analyze_raw(const domain::Image& image) override;
    domain::Image generate_fixture(const domain::Image& cover, domain::FixtureConfig config) override;
    domain::RawFidelity verify_fixture(const domain::Image& cover, const domain::Image& test,
                                       domain::FixtureConfig config) override;
};

} // namespace stegano::compute
