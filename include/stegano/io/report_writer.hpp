#pragma once

#include "stegano/domain/analysis.hpp"
#include "stegano/domain/fixture.hpp"

#include <filesystem>
#include <string>
#include <string_view>

namespace stegano::io {

enum class ReportFormat { text, json };

class ReportWriter {
public:
    static std::string render(const domain::AnalysisResult& result,
                              const std::filesystem::path& source, ReportFormat format);
    static std::string render(const domain::FidelityResult& result, ReportFormat format);
    static void write(const std::filesystem::path& path, std::string_view report);
};

} // namespace stegano::io
