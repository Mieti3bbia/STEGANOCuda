#pragma once

#include "stegano/compute/compute_backend.hpp"
#include "stegano/execution/performance.hpp"

namespace stegano::application {

class AnalysisService {
public:
    static domain::AnalysisResult analyze(const domain::Image& image,
                                          compute::IComputeBackend& backend,
                                          execution::Performance* performance = nullptr);
    static std::vector<domain::AnalysisResult> analyze_group(const std::vector<domain::Image>& images,
                                                             compute::IComputeBackend& backend,
                                                             bool packed, bool check_now);
    static std::vector<domain::AnalysisResult> analyze_packed(const std::vector<domain::Image>& images,
                                                              compute::IComputeBackend& backend) {
        return analyze_group(images, backend, true, true);
    }
};

} // namespace stegano::application
