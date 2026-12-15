#include "check.hpp"
#include "stegano/statistics/statistics_interpreter.hpp"

#include <cmath>
#include <iostream>
#include <numeric>

using namespace stegano::domain;

namespace {

// Use a single column so no RS groups are needed to exercise a histogram.
AnalysisResult interpret(const Histogram256& bins) {
    const auto count = std::accumulate(bins.begin(), bins.end(), std::size_t{});
    return stegano::statistics::StatisticsInterpreter::interpret(1, count, "test", {bins, {}});
}

void near(double actual, double expected) {
    test::check(std::abs(actual - expected) <= 1e-12, "wrong pair statistic or upper tail");
}

} // namespace

int main() try {
    const auto single = interpret({0, 10});
    near(single.pairs.q, 10);
    test::check(single.pairs.support == PairSupport::insufficient_pairs &&
                single.pairs.valid_pairs == 1 && single.chi_square.categories == 1 &&
                !single.chi_square.statistic && !single.chi_square.p_value,
                "one category cannot support a chi-square test");

    const auto balanced = interpret({5, 5, 0, 0, 7, 7});
    test::check(balanced.pairs.valid_pairs == 2 && balanced.pairs.sparse_pairs == 0 &&
                balanced.pairs.support == PairSupport::adequate_counts, "empty pair excluded");
    near(balanced.pairs.q, 0);
    near(balanced.chi_square.statistic.value(), 0);
    near(balanced.chi_square.p_value.value(), 1);

    // One representative per pair. Chi-square = 1/2 * Q without pooling.
    const auto two = interpret({7, 3, 3, 7});
    near(two.pairs.q, 3.2);
    near(two.chi_square.statistic.value(), 1.6);
    near(two.chi_square.p_value.value(), std::erfc(std::sqrt(0.8)));
    test::check(two.chi_square.degrees_of_freedom == 1 && two.chi_square.status == ChiStatus::ok,
                "two-category degrees of freedom");
    const auto three = interpret({10, 0, 10, 0, 0, 10});
    near(three.chi_square.statistic.value(), 15);
    near(three.chi_square.p_value.value(), std::exp(-7.5));

    // E=4 is insufficient. Pool 8+1 and merge the final 2 backwards with 9.
    const auto pooled = interpret({8, 0, 0, 1, 0, 9, 2, 0});
    test::check(pooled.pairs.support == PairSupport::sparse_pairs &&
                pooled.pairs.sparse_pairs == 3 && pooled.chi_square.categories == 2,
                "pooling or sparse support");
    near(pooled.pairs.q, 20);
    near(pooled.chi_square.statistic.value(), 49.0 / 18 + 49.0 / 22);
    const auto sparse = interpret({1, 0, 0, 1});
    test::check(sparse.chi_square.status == ChiStatus::insufficient_categories &&
                !sparse.chi_square.p_value && !sparse.chi_square.statistic,
                "sparse histogram must be inconclusive");

    Histogram256 full{};
    for (std::size_t i = 0; i < full.size(); i += 2) {
        full[i] = 7;
        full[i + 1] = 3;
    }
    const auto all = interpret(full);
    test::check(all.pairs.valid_pairs == 128 && all.chi_square.degrees_of_freedom == 127,
                "last pair or degrees of freedom");
    near(all.chi_square.statistic.value(), 102.4);
    // Independent 65-digit upper incomplete gamma evaluation, rounded to double.
    near(all.chi_square.p_value.value(), 0.94670161375834567);

    const auto extreme = interpret({4000, 0, 0, 4000});
    test::check(extreme.chi_square.status == ChiStatus::tail_underflow &&
                !extreme.chi_square.p_value && extreme.chi_square.statistic == 4000,
                "upper tail too small to represent");
    if (sizeof(std::size_t) >= 8) {
        constexpr std::uint64_t large = std::uint64_t{1} << 34;
        const auto wide = interpret({0, large, large, 0});
        near(wide.pairs.q, 2.0 * large);
        near(wide.chi_square.statistic.value(), large);
        const auto close = interpret({large + 1, large});
        test::check(close.pairs.q == 1.0 / (2.0 * large + 1), "near-balanced large pair");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
