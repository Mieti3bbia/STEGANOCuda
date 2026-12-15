#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace stegano::domain {

using Histogram256 = std::array<std::uint64_t, 256>;

struct RsTally {
    std::uint64_t regular{};
    std::uint64_t singular{};
    std::uint64_t unchanged{};
};

struct RsCounts {
    static constexpr std::size_t group_width = 4;
    std::uint64_t groups{};
    RsTally observed_positive;
    RsTally observed_negative;
    RsTally inverted_positive;
    RsTally inverted_negative;
};

struct RawAnalysis {
    Histogram256 histogram{};
    RsCounts rs;
};

enum class PairSupport { adequate_counts, sparse_pairs, insufficient_pairs };

struct PairAnalysis {
    double q{};
    std::size_t valid_pairs{};
    std::size_t sparse_pairs{};
    PairSupport support{PairSupport::insufficient_pairs};
};

enum class ChiStatus { ok, insufficient_categories, tail_underflow };

struct ChiSquare {
    std::size_t categories{};
    std::size_t degrees_of_freedom{};
    std::optional<double> statistic;
    std::optional<double> p_value;
    ChiStatus status{ChiStatus::insufficient_categories};
};

enum class RsStatus {
    ok, insufficient_groups, precision_limit, degenerate_equation, no_real_root,
    degenerate_root, ambiguous_root, singular_denominator, out_of_range
};

struct RsEstimate {
    RsStatus status;
    std::optional<double> rate_bpp;
};

struct AnalysisResult {
    std::size_t width;
    std::size_t height;
    std::string backend;
    RawAnalysis raw;
    PairAnalysis pairs;
    ChiSquare chi_square;
    RsEstimate rs;
};

} // namespace stegano::domain
