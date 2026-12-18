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

} // namespace stegano::application
