#pragma once

#include "stegano/domain/analysis.hpp"

namespace stegano::statistics {

class StatisticsInterpreter {
public:
    static domain::AnalysisResult interpret(std::size_t width, std::size_t height,
                                            std::string backend, domain::RawAnalysis raw);
};

} // namespace stegano::statistics
