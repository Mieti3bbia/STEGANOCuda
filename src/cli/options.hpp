#pragma once

#include "stegano/domain/matrix.hpp"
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
    std::optional<domain::MatrixConfig> matrix;
    domain::FixtureConfig trial{};
    // info and copy do not create a computation backend.
    std::optional<execution::ExecutionConfig> execution;
    std::optional<execution::Performance> performance;

    execution::Performance* measurements() { return performance ? &*performance : nullptr; }
};

std::string_view usage();
Options parse(int argc, char** argv);

} // namespace stegano::cli
