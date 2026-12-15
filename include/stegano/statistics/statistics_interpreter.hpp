#pragma once

#include "stegano/domain/analysis.hpp"
#include "stegano/domain/fixture.hpp"

namespace stegano::statistics {

class StatisticsInterpreter {
public:
    static domain::AnalysisResult interpret(std::size_t width, std::size_t height,
                                            std::string backend, domain::RawAnalysis raw);
    static domain::FidelityResult interpret_fidelity(const domain::FixtureManifest& manifest,
                                                     std::string backend, std::uint64_t observed_id,
                                                     domain::RawFidelity raw);
};

} // namespace stegano::statistics
