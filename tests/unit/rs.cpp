#include "check.hpp"
#include "stegano/application/analysis_service.hpp"
#include "stegano/compute/cpu_serial_backend.hpp"
#include "stegano/statistics/statistics_interpreter.hpp"

#include <cmath>
#include <iostream>

using namespace stegano;
using namespace stegano::domain;

namespace {

AnalysisResult analyze(const Image& image) {
    compute::CpuSerialBackend backend;
    return application::AnalysisService::analyze(image, backend);
}

void triple(const RsTally& t, std::uint64_t r, std::uint64_t s, std::uint64_t u) {
    test::check(t.regular == r && t.singular == s && t.unchanged == u,
                "unexpected RS classification");
}

void group(const Image::Pixels& pixels, const std::string& expected) {
    const auto result = analyze(Image(4, 1, pixels));
    const auto& rs = result.raw.rs;
    test::check(rs.groups == 1 && result.rs.status == RsStatus::insufficient_groups &&
                !result.rs.rate_bpp, "one group has no replication");
    std::size_t i = 0;
    for (const auto& t : {rs.observed_positive, rs.observed_negative,
                          rs.inverted_positive, rs.inverted_negative}) {
        const auto c = expected.at(i++);
        triple(t, c == 'R', c == 'S', c == 'U');
    }
}

// Exercise the solver separately from sampling. Each difference is R-S for G=4.
RsEstimate solve(int d0, int d1, int dm0, int dm1) {
    const auto tally = [](int d) {
        const auto n = static_cast<std::uint64_t>(std::abs(d));
        return RsTally{d > 0 ? n : 0, d < 0 ? n : 0, 4 - n};
    };
    RawAnalysis raw;
    raw.histogram[0] = 16;
    raw.rs = {4, tally(d0), tally(dm0), tally(d1), tally(dm1)};
    return statistics::StatisticsInterpreter::interpret(4, 4, "test", raw).rs;
}

void invalid(const RsEstimate& estimate, RsStatus expected) {
    test::check(estimate.status == expected && !estimate.rate_bpp, "wrong RS rejection");
}

} // namespace

int main() try {
    group({0, 0, 0, 0}, "RRRR");
    group({0, 1, 1, 0}, "SRSR");
    group({0, 2, 4, 6}, "UUUU");
    group({0, 1, 2, 3}, "URSR");
    group({0, 0, 255, 255}, "URRU");
    group({255, 0, 0, 255}, "SRRS");
    group({0, 255, 255, 0}, "SRRS");

    const auto narrow = analyze(Image(3, 3, Image::Pixels(9, 0)));
    test::check(narrow.raw.rs.groups == 0, "row boundary crossed");
    invalid(narrow.rs, RsStatus::insufficient_groups);
    const auto odd = analyze(Image(5, 3, {0, 0, 0, 0, 17,
                                         0, 0, 0, 0, 19,
                                         255, 0, 0, 255, 21}));
    const auto& counts = odd.raw.rs;
    test::check(counts.groups == 3 && odd.raw.histogram[21] == 1, "odd width tail");
    triple(counts.observed_positive, 2, 1, 0);
    triple(counts.observed_negative, 3, 0, 0);
    triple(counts.inverted_positive, 3, 0, 0);
    triple(counts.inverted_negative, 2, 1, 0);
    test::check(odd.rs.status == RsStatus::ok &&
                std::abs(odd.rs.rate_bpp.value() - (3 - std::sqrt(5.0)) / 2) < 1e-12,
                "wrong smaller-magnitude root or rate");

    invalid(analyze(Image(8, 1, {0, 1, 2, 3, 0, 1, 2, 3})).rs, RsStatus::no_real_root);
    invalid(analyze(Image(8, 1, {0, 0, 255, 255, 0, 0, 255, 255})).rs,
            RsStatus::ambiguous_root);
    invalid(analyze(Image(8, 1, {0, 2, 4, 6, 0, 2, 4, 6})).rs, RsStatus::degenerate_equation);
    test::check(analyze(Image(8, 1, Image::Pixels(8, 42))).rs.rate_bpp == 0.0, "zero rate");
    test::check(solve(1, -1, 2, 2).rate_bpp == 0.5, "linear branch");
    invalid(solve(1, 1, 1, -3), RsStatus::degenerate_root);
    invalid(solve(0, 0, 1, -1), RsStatus::singular_denominator);
    invalid(solve(0, 0, 1, -3), RsStatus::out_of_range);
    if (sizeof(std::size_t) >= 8) {
        constexpr std::uint64_t g = (std::uint64_t{1} << 50) + 1;
        const RsTally t{g, 0, 0};
        const RawAnalysis raw{{g * 4}, {g, t, t, t, t}};
        invalid(statistics::StatisticsInterpreter::interpret(
                    4, static_cast<std::size_t>(g), "test", raw).rs, RsStatus::precision_limit);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
