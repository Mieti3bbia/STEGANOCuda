#include "stegano/application/analysis_service.hpp"
#include "stegano/statistics/statistics_interpreter.hpp"

namespace stegano::application {

domain::AnalysisResult AnalysisService::analyze(const domain::Image& image,
                                              compute::IComputeBackend& backend) {
    return statistics::StatisticsInterpreter::interpret(
        image.width(), image.height(), std::string(backend.name()), backend.analyze_raw(image));
}

} // namespace stegano::application
