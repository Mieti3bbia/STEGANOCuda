#include "stegano/io/report_writer.hpp"
#include "stegano/io/fixture_files.hpp"
#include "report_format.hpp"
#include "write_new.hpp"

#include <stdexcept>

namespace stegano::io {

const char* fidelity_status(domain::FidelityStatus status) {
    switch (status) {
        case domain::FidelityStatus::ok: return "ok";
        case domain::FidelityStatus::recovery_mismatch: return "recovery_mismatch";
        case domain::FidelityStatus::fixture_mismatch: return "fixture_mismatch";
    }
    throw std::logic_error("unknown verification status");
}

namespace {

using namespace domain;
using detail::JsonObject;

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

void number(std::ostream& out, std::optional<double> value, const char* missing) {
    if (value) {
        out << *value;
    } else {
        out << missing;
    }
}

} // namespace

void detail::analysis_json(JsonObject& out, const domain::AnalysisResult& r, std::string_view source) {
    // The CLI and notebook share one schema. The histogram array index is the intensity, so
    // retain empty bins. Optional indicators use null and a status to distinguish unavailable
    // estimates from a measured zero.
    out.field("schema", "steganocuda.analysis.v1");
    out.field("source", source);
    out.field("backend", r.backend);
    out.field("width", r.width);
    out.field("height", r.height);
    out.field("pixels", r.width * r.height);
    out.numbers("histogram", r.raw.histogram);
    out.object("pairs", [&](JsonObject& pairs) {
        pairs.field("q", r.pairs.q);
        pairs.field("valid_pairs", r.pairs.valid_pairs);
        pairs.field("sparse_pairs", r.pairs.sparse_pairs);
        pairs.field("support", label(r.pairs.support));
    });
    out.object("chi_square", [&](JsonObject& chi) {
        chi.field("status", label(r.chi_square.status));
        chi.field("categories", r.chi_square.categories);
        chi.field("degrees_of_freedom", r.chi_square.degrees_of_freedom);
        chi.field("statistic", r.chi_square.statistic);
        chi.field("p_value", r.chi_square.p_value);
    });
    out.object("rs", [&](JsonObject& rs) {
        const auto& counts = r.raw.rs;
        rs.numbers("mask", std::array{0, 1, 1, 0});
        rs.field("groups", counts.groups);
        rs.field("ignored_pixels", r.width % RsCounts::group_width * r.height);
        const auto tally = [&](const char* key, const RsTally& t) {
            rs.object(key, [&](JsonObject& values) {
                values.field("regular", t.regular);
                values.field("singular", t.singular);
                values.field("unchanged", t.unchanged);
            });
        };
        tally("observed_positive", counts.observed_positive);
        tally("observed_negative", counts.observed_negative);
        tally("inverted_positive", counts.inverted_positive);
        tally("inverted_negative", counts.inverted_negative);
        rs.field("status", label(r.rs.status));
        rs.field("estimated_rate_bpp", r.rs.rate_bpp);
    });
    out.field("limitations", limitations);
}

namespace {

void analysis_text(std::ostream& out, const AnalysisResult& r, const std::string& source) {
    const auto& chi = r.chi_square;
    const auto& rs = r.raw.rs;
    out << std::setprecision(10) << "Image ";
    detail::quote(out, source);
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

void fidelity_json(JsonObject& out, const FidelityResult& r) {
    const auto& m = r.manifest;
    const auto& c = r.counts;
    out.field("schema", "steganocuda.fidelity.v1");
    out.field("status", fidelity_status(r.status));
    out.field("experiment_id", FixtureFiles::hex_id(m.experiment_id()));
    out.field("backend", r.backend);
    out.field("observed_id", FixtureFiles::hex_id(r.observed_id));
    out.field("pixels", m.width * m.height);
    out.field("bit_count", m.bit_count);
    out.decimal("requested_rate_bpp", m.config.rate_text());
    out.field("effective_rate_bpp", r.effective_rate_bpp);
    out.field("bit_errors", c.bit_errors);
    out.field("ber_status", r.ber ? "ok" : "not_applicable");
    out.field("ber", r.ber);
    out.field("unexpected_pixels", c.unexpected_pixels);
    out.field("changed_pixels", c.changed_pixels);
    out.field("changed_fraction", r.changed_fraction);
    out.field("max_abs_difference", c.max_abs_difference);
    out.field("squared_error_sum", c.squared_error_sum);
    out.field("mse", r.mse);
    out.field("psnr_status", r.psnr_db ? "ok" : "infinite");
    out.field("psnr_db", r.psnr_db);
}

} // namespace

std::string ReportWriter::render(const domain::AnalysisResult& result,
                                 const std::filesystem::path& source, ReportFormat format) {
    if (format == ReportFormat::json) {
        return detail::json_report([&](JsonObject& out) { analysis_json(out, result, source.u8string()); });
    }
    auto out = detail::report_stream();
    analysis_text(out, result, source.u8string());
    return out.str();
}

std::string ReportWriter::render(const domain::FidelityResult& r, ReportFormat format) {
    if (format == ReportFormat::json) {
        return detail::json_report([&](JsonObject& out) { fidelity_json(out, r); });
    }
    auto out = detail::report_stream();
    const auto& m = r.manifest;
    const auto& c = r.counts;
    const auto id = FixtureFiles::hex_id(m.experiment_id());
    out << std::setprecision(10) << "Experiment " << id << "  " << r.backend
        << "  " << fidelity_status(r.status) << "\nRequested bpp=" << m.config.rate_text()
        << "  effective bpp=" << r.effective_rate_bpp
        << "\nBit errors=" << c.bit_errors << '/' << m.bit_count
        << "  BER=";
    number(out, r.ber, "not applicable (clean control)");
    out << "\nUnexpected pixels vs expected fixture=" << c.unexpected_pixels
        << "\nChanged pixels vs cover=" << c.changed_pixels << '/' << m.width * m.height
        << "  fraction=" << r.changed_fraction << "  max absolute difference=" << c.max_abs_difference
        << "\nMSE=" << r.mse << "  PSNR (dB)=";
    number(out, r.psnr_db, "+infinity");
    out << "\nFidelity measures distortion only.\n";
    return out.str();
}

void ReportWriter::write(const std::filesystem::path& path, std::string_view report) {
    write_new(path, report);
}

} // namespace stegano::io
