#include "stegano/application/analysis_service.hpp"
#include "benchmark_runner.hpp"
#include "stegano/statistics/statistics_interpreter.hpp"

namespace stegano::application {

domain::AnalysisResult AnalysisService::analyze(const domain::Image& image,
                                               compute::IComputeBackend& backend,
                                               execution::Performance* performance) {
    return BenchmarkRunner::run(backend, performance,
        [&](auto& worker) { return worker.analyze_raw(image); },
        [&](auto& worker, domain::RawAnalysis raw) {
            return statistics::StatisticsInterpreter::interpret(
                image.width(), image.height(), std::string(worker.name()), std::move(raw));
        });
}

std::vector<domain::AnalysisResult> AnalysisService::analyze_packed(
    const std::vector<domain::Image>& images, compute::IComputeBackend& backend) {
    auto raw = backend.analyze_packed(images);
    if (raw.size() != images.size()) throw std::logic_error("incomplete CUDA batch");
    auto reference = compute::make_backend("cpu");
    std::vector<domain::AnalysisResult> results;
    results.reserve(images.size());
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto& image = images[i];
        statistics::require_agreement(reference->analyze_raw(image), raw[i]);
        results.push_back(statistics::StatisticsInterpreter::interpret(
            image.width(), image.height(), std::string(backend.name()), std::move(raw[i])));
    }
    return results;
}

} // namespace stegano::application
