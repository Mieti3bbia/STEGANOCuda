#include "stegano/statistics/result_comparator.hpp"

#include <stdexcept>
#include <string>

namespace stegano::statistics {
namespace {

void exact(const std::string& field, std::uint64_t reference, std::uint64_t actual) {
    if (reference != actual) {
        throw std::runtime_error("CPU comparison failed at " + field + ": expected " +
                                 std::to_string(reference) + ", received " + std::to_string(actual));
    }
}

void tally(const std::string& field, const domain::RsTally& a, const domain::RsTally& b) {
    exact(field + ".regular", a.regular, b.regular);
    exact(field + ".singular", a.singular, b.singular);
    exact(field + ".unchanged", a.unchanged, b.unchanged);
}

} // namespace

void require_agreement(const domain::RawAnalysis& a, const domain::RawAnalysis& b) {
    // Compare counts before interpreting frequencies. Distinct histograms can yield the same Q,
    // so check each bin and RS class. Integer arithmetic requires exact equality.
    for (std::size_t i = 0; i < a.histogram.size(); ++i) {
        if (a.histogram[i] != b.histogram[i]) {
            exact("histogram[" + std::to_string(i) + "]", a.histogram[i], b.histogram[i]);
        }
    }
    exact("rs.groups", a.rs.groups, b.rs.groups);
    tally("observed_positive", a.rs.observed_positive, b.rs.observed_positive);
    tally("observed_negative", a.rs.observed_negative, b.rs.observed_negative);
    tally("inverted_positive", a.rs.inverted_positive, b.rs.inverted_positive);
    tally("inverted_negative", a.rs.inverted_negative, b.rs.inverted_negative);
}

void require_agreement(const domain::RawFidelity& a, const domain::RawFidelity& b) {
    exact("bit_errors", a.bit_errors, b.bit_errors);
    exact("unexpected_pixels", a.unexpected_pixels, b.unexpected_pixels);
    exact("changed_pixels", a.changed_pixels, b.changed_pixels);
    exact("squared_error_sum", a.squared_error_sum, b.squared_error_sum);
    exact("max_abs_difference", a.max_abs_difference, b.max_abs_difference);
}

void require_agreement(const domain::Image& a, const domain::Image& b) {
    exact("width", a.width(), b.width());
    exact("height", a.height(), b.height());
    exact("size", a.pixels().size(), b.pixels().size());
    for (std::size_t i = 0; i < a.pixels().size(); ++i) {
        if (a.pixels()[i] != b.pixels()[i]) {
            exact("pixel[" + std::to_string(i) + "]", a.pixels()[i], b.pixels()[i]);
        }
    }
}

} // namespace stegano::statistics
