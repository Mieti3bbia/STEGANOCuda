#pragma once

#include "stegano/compute/compute_backend.hpp"
#include "stegano/execution/performance.hpp"

namespace stegano::application {

class FixtureService {
public:
    static domain::GeneratedFixture generate(const domain::Image& cover,
                                             domain::FixtureConfig config,
                                             compute::IComputeBackend& backend,
                                             execution::Performance* performance = nullptr);
    static domain::FidelityResult verify(const domain::Image& cover, const domain::Image& test,
                                         const domain::FixtureManifest& manifest,
                                         compute::IComputeBackend& backend,
                                         execution::Performance* performance = nullptr);
};

} // namespace stegano::application
