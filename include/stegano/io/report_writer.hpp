#pragma once

#include "stegano/domain/analysis.hpp"
#include "stegano/application/batch_executor.hpp"
#include "stegano/domain/fixture.hpp"
#include "stegano/execution/performance.hpp"

#include <filesystem>
#include <string>
#include <string_view>

namespace stegano::io {

enum class ReportFormat { text, json };

// The verification result and its execution record share this vocabulary.
const char* fidelity_status(domain::FidelityStatus status);

struct ExecutionReport {
    std::string_view command, backend;
    const execution::Options& requested;
    const execution::DeviceRun* device;
    const domain::Image& input;
    std::optional<std::uint64_t> experiment_id;
    std::string_view outcome;
    const execution::Performance* performance{};
    const execution::CpuRun* cpu_run{};
};

class ReportWriter {
public:
    // Self-contained interactive response. The backend owns the borrowed pointers and may update
    // the records on its next invocation.
    static std::string single_analysis(const domain::AnalysisResult& result, std::string_view source,
                                       const execution::DeviceRun* device, const execution::CpuRun* cpu);
    static std::string batch(const execution::BatchPlan& plan, const std::vector<application::ImageJob>& jobs,
                             const application::BatchResult& result, const execution::Options& requested,
                             ReportFormat format);
    static std::string render(const ExecutionReport& report);
    static std::string performance_text(const execution::Performance& performance,
                                        const execution::DeviceRun* device);
    static std::string render(const domain::AnalysisResult& result,
                              const std::filesystem::path& source, ReportFormat format);
    static std::string render(const domain::FidelityResult& result, ReportFormat format);
    static void write(const std::filesystem::path& path, std::string_view report);
};

} // namespace stegano::io
