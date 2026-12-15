#pragma once

#include "stegano/compute/compute_backend.hpp"

namespace stegano::application {

class AnalysisService {
public:
    static domain::AnalysisResult analyze(const domain::Image& image,
                                          compute::IComputeBackend& backend);
};

} // namespace stegano::application
