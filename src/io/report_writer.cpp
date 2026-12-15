#include "stegano/io/report_writer.hpp"
#include "write_new.hpp"

#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace stegano::io {
namespace {

using namespace domain;

const char* label(PairSupport support) {
    switch (support) {
        case PairSupport::adequate_counts: return "adequate_counts";
        case PairSupport::sparse_pairs: return "sparse_pairs";
        case PairSupport::insufficient_pairs: return "insufficient_pairs";
    }
    throw std::logic_error("unknown pair support");
}

const char* label(ChiStatus status) {
    switch (status) {
        case ChiStatus::ok: return "ok";
        case ChiStatus::insufficient_categories: return "insufficient_categories";
        case ChiStatus::tail_underflow: return "tail_underflow";
    }
    throw std::logic_error("unknown chi-square status");
}

const char* label(RsStatus status) {
    switch (status) {
        case RsStatus::ok: return "ok";
        case RsStatus::insufficient_groups: return "insufficient_groups";
        case RsStatus::precision_limit: return "precision_limit";
        case RsStatus::degenerate_equation: return "degenerate_equation";
        case RsStatus::no_real_root: return "no_real_root";
        case RsStatus::degenerate_root: return "degenerate_root";
        case RsStatus::ambiguous_root: return "ambiguous_root";
        case RsStatus::singular_denominator: return "singular_denominator";
        case RsStatus::out_of_range: return "out_of_range";
    }
    throw std::logic_error("unknown RS status");
}

constexpr auto limitations =
    "The chi-square tail assumes balanced random replacement. RS depends on image structure "
    "and can be unreliable for small or noisy samples. Neither proves hidden content.";

void quote(std::ostream& out, const std::string& value) {
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (char ch : value) {
        const auto byte = static_cast<unsigned char>(ch);
        if (ch == '"' || ch == '\\') {
            out << '\\' << ch;
        } else if (byte < 32) {
            out << "\\u00" << hex[byte >> 4] << hex[byte & 15];
        } else {
            out << ch;
        }
    }
    out << '"';
}

void number(std::ostream& out, std::optional<double> value, const char* missing = "null") {
    if (value) {
        out << *value;
    } else {
        out << missing;
    }
}

void json(std::ostream& out, const AnalysisResult& r, const std::string& source) {
    const auto& chi = r.chi_square;
    const auto& rs = r.raw.rs;
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "{\"schema\":\"steganocuda.analysis.v1\",\"source\":";
    quote(out, source);
    out << ",\"backend\":";
    quote(out, r.backend);
    out << ",\"width\":" << r.width << ",\"height\":" << r.height
        << ",\"pixels\":" << r.width * r.height << ",\"histogram\":[";
    for (std::size_t i = 0; i < r.raw.histogram.size(); ++i) {
        out << (i ? "," : "") << r.raw.histogram[i];
    }
    out << "],\"pairs\":{\"q\":" << r.pairs.q << ",\"valid_pairs\":" << r.pairs.valid_pairs
        << ",\"sparse_pairs\":" << r.pairs.sparse_pairs
        << ",\"support\":\"" << label(r.pairs.support) << "\"}"
        << ",\"chi_square\":{\"status\":\"" << label(chi.status)
        << "\",\"categories\":" << chi.categories
        << ",\"degrees_of_freedom\":" << chi.degrees_of_freedom << ",\"statistic\":";
    number(out, chi.statistic);
    out << ",\"p_value\":";
    number(out, chi.p_value);
    out << "},\"rs\":{\"mask\":[0,1,1,0],\"groups\":" << rs.groups
        << ",\"ignored_pixels\":" << r.width % RsCounts::group_width * r.height;
    const auto tally = [&out](const char* key, const RsTally& t) {
        out << ",\"" << key << "\":{\"regular\":" << t.regular << ",\"singular\":"
            << t.singular << ",\"unchanged\":" << t.unchanged << "}";
    };
    tally("observed_positive", rs.observed_positive);
    tally("observed_negative", rs.observed_negative);
    tally("inverted_positive", rs.inverted_positive);
    tally("inverted_negative", rs.inverted_negative);
    out << ",\"status\":\"" << label(r.rs.status) << "\",\"estimated_rate_bpp\":";
    number(out, r.rs.rate_bpp);
    out << "},\"limitations\":\"" << limitations << "\"}\n";
}

void text(std::ostream& out, const AnalysisResult& r, const std::string& source) {
    const auto& chi = r.chi_square;
    const auto& rs = r.raw.rs;
    out << std::setprecision(10) << "Image ";
    quote(out, source);
    out << "  " << r.width << " x " << r.height << "  " << r.backend
        << "\nHistogram (intensity=count, nonzero bins)\n";
    for (std::size_t i = 0; i < r.raw.histogram.size(); ++i) {
        if (r.raw.histogram[i]) {
            out << i << '=' << r.raw.histogram[i] << ' ';
        }
    }
    out << "\nPair score Q=" << r.pairs.q << "  valid pairs=" << r.pairs.valid_pairs
        << "  sparse pairs=" << r.pairs.sparse_pairs << "  " << label(r.pairs.support)
        << "\nChi-square=";
    number(out, chi.statistic, "unavailable");
    out << "  categories=" << chi.categories << "  df=" << chi.degrees_of_freedom
        << "  upper-tail p=";
    number(out, chi.p_value, "unavailable");
    out << "  " << label(chi.status)
        << "\nRS horizontal mask [0,1,1,0]  groups=" << rs.groups
        << "  excluded pixels=" << r.width % RsCounts::group_width * r.height
        << "\n                    regular   singular  unchanged\n";
    const auto tally = [&out](const char* key, const RsTally& t) {
        out << key << std::setw(11) << t.regular << std::setw(11) << t.singular
            << std::setw(11) << t.unchanged << '\n';
    };
    tally("Observed +M     ", rs.observed_positive);
    tally("Observed -M     ", rs.observed_negative);
    tally("Inverted +M     ", rs.inverted_positive);
    tally("Inverted -M     ", rs.inverted_negative);
    out << "RS estimate (bits/pixel)=";
    number(out, r.rs.rate_bpp, "unavailable");
    out << "  " << label(r.rs.status) << '\n' << limitations << '\n';
}

} // namespace

std::string ReportWriter::render(const domain::AnalysisResult& result,
                                 const std::filesystem::path& source, ReportFormat format) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.exceptions(std::ios::failbit | std::ios::badbit);
    if (format == ReportFormat::json) {
        json(out, result, source.u8string());
    } else {
        text(out, result, source.u8string());
    }
    return out.str();
}

void ReportWriter::write(const std::filesystem::path& path, std::string_view report) {
    write_new(path, report);
}

} // namespace stegano::io
