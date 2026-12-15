#pragma once

#include "stegano/compute/compute_backend.hpp"

namespace stegano::compute {

class CpuSerialBackend final : public IComputeBackend {
public:
    std::string_view name() const noexcept override { return "cpu-serial"; }
    domain::RawAnalysis analyze_raw(const domain::Image& image) override;
};

} // namespace stegano::compute
