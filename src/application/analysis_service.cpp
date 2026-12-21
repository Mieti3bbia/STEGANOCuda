#include "stegano/application/analysis_service.hpp"
#include "benchmark_runner.hpp"
#include "stegano/statistics/statistics_interpreter.hpp"

namespace stegano::application {

domain::AnalysisResult AnalysisService::analyze(const domain::Image& image,
                                               compute::IComputeBackend& backend,
                                               execution::Performance* performance) {
    auto result = BenchmarkRunner::run(backend, performance,
        [&](auto& worker) { return worker.analyze_raw(image); },
        [&](auto& worker, domain::RawAnalysis raw) {
            return statistics::StatisticsInterpreter::interpret(
                image.width(), image.height(), std::string(worker.name()), std::move(raw));
        });
    backend.check_tiles(image, result.raw, performance ? performance->warmup : 0,
                        performance ? performance->repetitions : 1);
    return result;
}

std::vector<domain::AnalysisResult> AnalysisService::analyze_group(
    const std::vector<domain::Image>& images, compute::IComputeBackend& backend,
    bool packed, bool check_now) {
    std::vector<domain::RawAnalysis> raw;
    if (packed) raw = backend.analyze_packed(images);
    else if (images.size() == 1) raw.push_back(backend.analyze_raw(images.front()));
    if (raw.size() != images.size()) throw std::logic_error("incomplete analysis group");
    auto reference = check_now && backend.device_run() ? compute::make_backend("cpu") : nullptr;
    std::vector<domain::AnalysisResult> results;
    results.reserve(images.size());
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto& image = images[i];
        if (reference) statistics::require_agreement(reference->analyze_raw(image), raw[i]);
        results.push_back(statistics::StatisticsInterpreter::interpret(
            image.width(), image.height(), std::string(backend.name()), std::move(raw[i])));
    }
    return results;
}

} // namespace stegano::application
