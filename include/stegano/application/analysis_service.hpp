#pragma once

#include "stegano/compute/compute_backend.hpp"
#include "stegano/execution/performance.hpp"

namespace stegano::application {

class AnalysisService {
public:
    static domain::AnalysisResult analyze(const domain::Image& image,
                                          compute::IComputeBackend& backend,
                                          execution::Performance* performance = nullptr);
};

} // namespace stegano::application
