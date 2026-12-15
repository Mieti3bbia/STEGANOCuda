#pragma once

#include "stegano/compute/compute_backend.hpp"

namespace stegano::application {

class FixtureService {
public:
    static domain::GeneratedFixture generate(const domain::Image& cover,
                                             domain::FixtureConfig config,
                                             compute::IComputeBackend& backend);
    static domain::FidelityResult verify(const domain::Image& cover, const domain::Image& test,
                                         const domain::FixtureManifest& manifest,
                                         compute::IComputeBackend& backend);
};

} // namespace stegano::application
