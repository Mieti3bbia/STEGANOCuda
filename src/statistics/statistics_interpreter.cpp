#include "stegano/statistics/statistics_interpreter.hpp"
#include "stegano/domain/image.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace stegano::statistics {
namespace {

using namespace domain;

void validate(const RawAnalysis& raw, std::size_t width, std::size_t height) {
    // Check conservation independently of the backend. The 256 bins must cover every pixel. Each
    // of the four RS tables covers floor(width/4) * height groups in mutually exclusive regular,
    // singular and unchanged classes. Decrement a budget so even corrupt counts cannot wrap a
    // sum.
    auto remaining = Image::checked_pixel_count(width, height);
    for (auto bin : raw.histogram) {
        if (bin > remaining) {
            throw std::invalid_argument("histogram exceeds image size");
        }
        remaining -= static_cast<std::size_t>(bin);
    }
    if (remaining != 0) {
        throw std::invalid_argument("incomplete histogram");
    }

    const auto& rs = raw.rs;
    const auto groups = (width / RsCounts::group_width) * height;
    if (rs.groups != groups) {
        throw std::invalid_argument("wrong RS group count for image dimensions");
    }
    for (const auto& t : {rs.observed_positive, rs.observed_negative,
                          rs.inverted_positive, rs.inverted_negative}) {
        if (t.regular > groups || t.singular > groups - t.regular ||
            t.unchanged != groups - t.regular - t.singular) {
            throw std::invalid_argument("inconsistent RS classification counts");
        }
    }
}

// Intensities 2k and 2k+1 differ only in the least significant bit. Here even and odd count
// their frequencies across the image, regardless of spatial location.
struct Pair {
    std::uint64_t even{};
    std::uint64_t odd{};

    std::uint64_t total() const { return even + odd; }

    void add(Pair v) {
        even += v.even;
        odd += v.odd;
    }

    long double score() const {
        // Form the absolute difference without unsigned underflow or loss of low bits.
        const auto diff = static_cast<long double>(even >= odd ? even - odd : odd - even);
        return diff * diff / static_cast<long double>(total());
    }
};

// Q(df/2, statistic/2), upper regularized gamma. Since 1 <= df <= 127,
// use at most 63 positive recurrence terms (DLMF 8.4.5, 8.4.6 and 8.8.2).
double upper_tail(std::size_t df, long double statistic) {
    if (statistic == 0) {
        return 1;
    }
    const auto z = statistic / 2;
    const bool odd = df % 2 != 0;
    long double tail = odd ? std::erfc(std::sqrt(z)) : std::exp(-z);
    const auto log_z = std::log(z);
    for (long double a = odd ? 0.5L : 1.0L; a < static_cast<long double>(df) / 2; ++a) {
        tail += std::exp(a * log_z - z - std::lgamma(a + 1));
    }
    // A sum of positive floating-point terms may round just above unity.
    return static_cast<double>(std::min(tail, 1.0L));
}

void interpret_pairs(const Histogram256& histogram, PairAnalysis& pairs, ChiSquare& chi) {
    // Compute two quantities from the same pairs. Q sums (even - odd)^2 / (even + odd) over all
    // nonempty pairs, including sparse ones. The P01 test pools adjacent pairs until the
    // expected count per parity, (even + odd)/2, exceeds four.
    constexpr std::uint64_t minimum_total = 9; // P01 requires expected count > 4.
    std::array<Pair, 128> categories{};
    Pair pending;
    long double q = 0;
    for (std::size_t i = 0; i < histogram.size(); i += 2) {
        const Pair pair{histogram[i], histogram[i + 1]};
        if (pair.total() == 0) {
            continue;
        }
        ++pairs.valid_pairs;
        if (pair.total() < minimum_total) {
            ++pairs.sparse_pairs;
        }
        q += pair.score();

        // Pool only for the P01 test. Merge a final short run backwards.
        pending.add(pair);
        if (pending.total() >= minimum_total) {
            categories[chi.categories++] = pending;
            pending = {};
        }
    }
    pairs.q = static_cast<double>(q);
    if (pairs.valid_pairs >= 2) {
        pairs.support = pairs.sparse_pairs ? PairSupport::sparse_pairs : PairSupport::adequate_counts;
    }
    // A degree of freedom requires at least two categories. Otherwise Q remains available and
    // the p-value stays absent. Fold any short remainder into the last valid category.
    if (chi.categories < 2) {
        return;
    }
    categories[chi.categories - 1].add(pending);
    long double statistic = 0;
    for (std::size_t i = 0; i < chi.categories; ++i) {
        // (even - (even+odd)/2)^2 / ((even+odd)/2) = score / 2.
        statistic += categories[i].score() / 2;
    }
    chi.statistic = static_cast<double>(statistic);
    chi.degrees_of_freedom = chi.categories - 1;
    // Probability under the test model of a statistic at least this large. It does not measure
    // the probability of a hidden message. Report underflow separately.
    const auto p = upper_tail(chi.degrees_of_freedom, statistic);
    if (p == 0) {
        chi.status = ChiStatus::tail_underflow;
        return;
    }
    chi.status = ChiStatus::ok;
    chi.p_value = p;
}

long double difference(const RsTally& t) {
    return static_cast<long double>(t.regular) - static_cast<long double>(t.singular);
}

RsEstimate estimate(const RsCounts& rs) {
    // The four R-S differences describe two image states (observed and LSB-inverted) with two
    // masks (+M and -M). Their common normalization factor cancels in the RS equation a*x² + b*x
    // + c = 0.
    if (rs.groups < 2) {
        return {RsStatus::insufficient_groups, std::nullopt};
    }
    if (rs.groups > (std::uint64_t{1} << 50)) {
        return {RsStatus::precision_limit, std::nullopt};
    }
    // P02 section 3 and P03 p. 25. All four differences share a denominator.
    const auto d0 = difference(rs.observed_positive);
    const auto d1 = difference(rs.inverted_positive);
    const auto dm0 = difference(rs.observed_negative);
    const auto dm1 = difference(rs.inverted_negative);
    const auto a = 2 * (d1 + d0);
    const auto b = dm0 - dm1 - d1 - 3 * d0;
    const auto c = d0 - dm0;
    constexpr auto tolerance = 32 * std::numeric_limits<long double>::epsilon();
    long double x;
    if (a == 0) {
        // If the quadratic term vanishes, solve a linear equation. With b also zero there is no
        // unique estimate.
        if (b == 0) {
            return {RsStatus::degenerate_equation, std::nullopt};
        }
        x = -c / b;
    } else {
        const auto product = 4 * a * c;
        const auto discriminant = std::fma(b, b, -product);
        const auto error = tolerance * (b * b + std::abs(product));
        if (discriminant < -error) {
            return {RsStatus::no_real_root, std::nullopt};
        }
        if (discriminant <= error) {
            return {RsStatus::degenerate_root, std::nullopt};
        }
        if (b == 0) {
            return {RsStatus::ambiguous_root, std::nullopt};
        }
        // Choose the root with smaller magnitude. Add terms of the same sign when computing q to
        // avoid cancellation. Since q/a has larger magnitude and the product of the roots is
        // c/a, the other root is c/q.
        const auto q = -0.5L * (b + std::copysign(std::sqrt(discriminant), b));
        x = c / q;
    }
    // The final transformation is singular at 1/2. An explicit status distinguishes an
    // impossible estimate from a valid zero.
    if (std::abs(x - 0.5L) <= tolerance) {
        return {RsStatus::singular_denominator, std::nullopt};
    }
    const auto rate = x / (x - 0.5L);
    if (!std::isfinite(rate) || rate < 0 || rate > 1) {
        return {RsStatus::out_of_range, std::nullopt};
    }
    return {RsStatus::ok, rate == 0 ? 0.0 : static_cast<double>(rate)};
}

} // namespace

domain::AnalysisResult StatisticsInterpreter::interpret(std::size_t width, std::size_t height,
                                                        std::string backend, domain::RawAnalysis raw) {
    validate(raw, width, height);
    PairAnalysis pairs;
    ChiSquare chi;
    interpret_pairs(raw.histogram, pairs, chi);
    const auto rs = estimate(raw.rs);
    return {width, height, std::move(backend), std::move(raw), pairs, chi, rs};
}

} // namespace stegano::statistics
