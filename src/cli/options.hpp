#pragma once

#include "stegano/application/batch_executor.hpp"
#include "stegano/io/report_writer.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace stegano::cli {

struct Options {
    std::string_view command;
    execution::Options requested;
    std::string input, output, manifest, cover, execution_output;
    io::ReportFormat format{io::ReportFormat::text};
    // Interactive requests include the effective configuration on stdout. Keep this response
    // separate from the file formats used for experiment replay.
    bool inline_analysis{};
    std::optional<domain::MatrixConfig> matrix;
    domain::FixtureConfig trial{};
    // info and copy do not create a computation backend.
    std::optional<execution::ExecutionConfig> execution;
    std::optional<execution::Performance> performance;
    std::vector<application::ImageJob> jobs;
    std::optional<execution::BatchPlan> batch;

    execution::Performance* measurements() { return performance ? &*performance : nullptr; }
};

std::string_view usage();
Options parse(int argc, char** argv);
Options parse_workload(std::string_view command, execution::Options flags,
                       std::optional<std::size_t> benchmark_job_limit = {});
execution::Options read_flags(int argc, char** argv);
// Both entry points consume their own flags before parsing backend options.
std::string take(execution::Options& flags, const char* key, bool required = false);
execution::Performance benchmark_timing(execution::Options& flags);

} // namespace stegano::cli
