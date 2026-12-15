#include "check.hpp"
#include "stegano/application/analysis_service.hpp"
#include "stegano/compute/cpu_serial_backend.hpp"
#include "stegano/statistics/statistics_interpreter.hpp"

#include <iostream>
#include <limits>
#include <numeric>

using namespace stegano;
using namespace stegano::domain;

namespace {

void check_bins(const Image& image, const Histogram256& expected) {
    compute::CpuSerialBackend backend;
    const auto original = image.pixels();
    const auto result = application::AnalysisService::analyze(image, backend);
    test::check(result.raw.histogram == expected, "histogram mismatch");
    test::check(result.backend == "cpu-serial", "missing backend identity");
    test::check(image.pixels() == original, "analysis mutated the image");
    test::check(std::accumulate(expected.begin(), expected.end(), std::uint64_t{}) ==
                original.size(), "histogram sum");
}

void check_validation() {
    RawAnalysis raw;
    const auto interpret = [&] { statistics::StatisticsInterpreter::interpret(4, 1, "test", raw); };
    raw.rs.groups = 1;
    raw.rs.observed_positive = raw.rs.observed_negative =
        raw.rs.inverted_positive = raw.rs.inverted_negative = {1, 0, 0};
    test::expect_error<std::invalid_argument>("empty histogram", interpret);
    raw.histogram[0] = 5;
    raw.histogram[1] = std::numeric_limits<std::uint64_t>::max();
    test::expect_error<std::invalid_argument>("wrapping histogram sum", interpret);
    raw.histogram = {4};
    interpret();
    raw.rs.groups = 2;
    test::expect_error<std::invalid_argument>("wrong number of groups", interpret);
    raw.rs.groups = 1;
    raw.rs.inverted_negative = {2, std::numeric_limits<std::uint64_t>::max(), 0};
    test::expect_error<std::invalid_argument>("wrapping classification sum", interpret);
    raw.rs.inverted_negative = {0, 0, 0};
    test::expect_error<std::invalid_argument>("missing classifications", interpret);
    test::expect_error<std::invalid_argument>("unsupported backend", [] {
        compute::make_backend("cuda");
    });
}

} // namespace

int main() try {
    Histogram256 bins{};
    bins[255] = 1;
    check_bins(Image(1, 1, {255}), bins);
    bins[255] = 15;
    check_bins(Image(3, 5, Image::Pixels(15, 255)), bins);
    bins[0] = 5;
    bins[255] = 4;
    check_bins(Image(3, 3, {0, 255, 0, 255, 0, 255, 0, 255, 0}), bins);

    bins = {};
    bins[102] = 2;
    bins[14] = bins[20] = bins[71] = bins[92] = bins[106] = bins[179] = bins[188] = 1;
    check_bins(Image(3, 3, {102, 179, 92, 14, 106, 71, 188, 20, 102}), bins);

    Image::Pixels gradient(256);
    std::iota(gradient.begin(), gradient.end(), 0);
    bins.fill(1);
    check_bins(Image(16, 16, gradient), bins);
    check_validation();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
