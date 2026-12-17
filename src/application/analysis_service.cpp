#include "stegano/application/analysis_service.hpp"
#include "stegano/statistics/result_comparator.hpp"
#include "stegano/statistics/statistics_interpreter.hpp"

namespace stegano::application {

domain::AnalysisResult AnalysisService::analyze(const domain::Image& image,
                                              compute::IComputeBackend& backend) {
    // Backends return integer counts. Before interpreting a GPU result,
    // compare it with a fresh CPU pass over the very same raster. This check
    // is outside the CUDA timings shown in the execution report.
    const auto raw = backend.analyze_raw(image);
    if (backend.device_run()) {
        statistics::require_agreement(compute::make_backend("cpu")->analyze_raw(image), raw);
    }
    return statistics::StatisticsInterpreter::interpret(
        image.width(), image.height(), std::string(backend.name()), raw);
}

} // namespace stegano::application
