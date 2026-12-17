#include "stegano/io/report_writer.hpp"
#include "stegano/io/fixture_files.hpp"
#include "write_new.hpp"

#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace stegano::io {
namespace {

using namespace domain;

const char* label(FidelityStatus status) {
    switch (status) {
        case FidelityStatus::ok: return "ok";
        case FidelityStatus::recovery_mismatch: return "recovery_mismatch";
        case FidelityStatus::fixture_mismatch: return "fixture_mismatch";
    }
    throw std::logic_error("unknown verification status");
}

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

void quote(std::ostream& out, std::string_view value) {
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

void shape(std::ostream& out, execution::Shape value) {
    out << '[' << value.x << ',' << value.y << ',' << value.z << ']';
}

void device_json(std::ostream& out, const execution::DeviceRun& d) {
    out << "{\"ordinal\":" << d.ordinal << ",\"visible_devices\":" << d.visible_devices
        << ",\"model\":";
    quote(out, d.model);
    out << ",\"uuid\":\"" << d.uuid << "\",\"compute_capability\":\"" << d.major << '.' << d.minor
        << "\",\"sm_count\":" << d.sm_count << ",\"warp_size\":" << d.limits.warp_size
        << ",\"driver_api_version\":" << d.driver << ",\"runtime_version\":" << d.runtime
        << ",\"toolkit_version\":" << d.toolkit << ",\"max_block_dim\":";
    shape(out, d.limits.block);
    out << ",\"max_grid_dim\":";
    shape(out, d.limits.grid);
    out << ",\"max_threads_per_block\":" << d.limits.threads_per_block
        << ",\"max_threads_per_sm\":" << d.limits.threads_per_sm
        << ",\"copy_engines\":" << d.limits.copy_engines
        << ",\"shared_bytes_per_block\":" << d.limits.shared_bytes
        << ",\"optin_shared_bytes_per_block\":" << d.limits.optin_shared_bytes
        << ",\"total_bytes\":" << d.total_memory << ",\"free_bytes_before_allocation\":" << d.free_memory
        << ",\"allocation_bytes\":" << d.allocation_bytes << '}';
}

void tuning_json(std::ostream& out, const execution::Launch& p) {
    using namespace execution;
    const auto& t = p.tuning;
    out << ",\"instances\":" << p.instances
        << ",\"traversal\":\"" << (t.tile_width ? "tiled" : "stride") << '"';
    if (t.tile_width) {
        out << ",\"tile_width\":" << t.tile_width << ",\"tile_height\":" << t.tile_height
            << ",\"tile_area\":" << std::uint64_t{t.tile_width} * t.tile_height;
    } else {
        out << ",\"elements_per_thread\":" << t.elements;
    }
    out << ",\"aggregation\":\"" << name(t.aggregation)
        << "\",\"reduction\":\"" << name(t.reduction)
        << "\",\"required_shared_bytes\":" << p.required_bytes
        << ",\"partial_bytes\":" << p.partial_bytes;
    if (p.kernel == Kernel::histogram) {
        const bool shared = t.aggregation == Aggregation::block || t.aggregation == Aggregation::partial;
        out << ",\"memory_strategy\":\"" << (shared ? "shared" : "global") << '"';
        if (shared) {
            out << ",\"partial_histograms\":" << t.replicas << ",\"padding\":" << t.padding;
        }
    }
    if (t.reduction == Reduction::shuffle || t.aggregation == Aggregation::warp) {
        out << ",\"subgroup_size\":" << t.subgroup;
    }
}

void launch_json(std::ostream& out, const execution::Launch& p, bool optimized) {
    out << "{\"kernel\":\"" << execution::name(p.kernel) << "\",\"status\":\""
        << (p.work_items ? "completed" : "no_work") << "\",\"geometry\":\""
        << (p.spatial ? "2d" : "1d") << "\",\"grid_mode\":\"" << execution::name(p.mode)
        << "\",\"automatic_block\":" << p.automatic_block
        << ",\"block_reduced_for_limits\":" << p.reduced_block
        << ",\"limited_grid\":" << p.limited_grid
        << ",\"columns\":" << p.columns << ",\"rows\":" << p.rows
        << ",\"work_items\":" << p.work_items << ",\"block_dim\":";
    shape(out, p.block);
    out << ",\"grid_dim\":";
    if (p.work_items) shape(out, p.grid);
    else out << "null";
    out << ",\"threads_per_block\":" << p.threads_per_block << ",\"blocks\":" << p.blocks
        << ",\"launched_threads\":" << p.threads << ",\"warps_per_block\":" << p.warps_per_block
        << ",\"launched_warps\":" << p.warps << ",\"logical_lane_utilization\":";
    if (p.work_items) out << p.lane_fill;
    else out << "null";
    out << ",\"kernel_max_threads\":" << p.limits.threads_per_block
        << ",\"registers_per_thread\":" << p.limits.registers_per_thread
        << ",\"static_shared_bytes\":" << p.limits.static_shared_bytes
        << ",\"max_dynamic_shared_bytes\":" << p.limits.max_dynamic_bytes
        << ",\"dynamic_shared_bytes\":" << p.dynamic_bytes
        << ",\"max_resident_warps_per_sm\":" << p.max_warps_per_sm
        << ",\"theoretical_active_blocks_per_sm\":";
    if (p.work_items) out << p.active_blocks_per_sm;
    else out << "null";
    out << ",\"theoretical_active_warps_per_sm\":";
    if (p.work_items) out << p.active_warps_per_sm;
    else out << "null";
    out << ",\"theoretical_occupancy\":";
    if (p.work_items) out << p.theoretical_occupancy;
    else out << "null";
    if (optimized) tuning_json(out, p);
    out << ",\"achieved_occupancy\":null,\"achieved_occupancy_status\":\""
        << (p.work_items ? "not_profiled" : "no_work") << "\"}";
}

} // namespace

std::string ReportWriter::render(const ExecutionReport& r) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::boolalpha << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "{\"schema\":\"steganocuda.execution.v1\",\"command\":";
    quote(out, r.command);
    out << ",\"status\":";
    quote(out, r.outcome);
    out << ",\"requested\":{";
    bool first = true;
    for (const auto& option : r.requested) {
        if (!first) out << ',';
        first = false;
        quote(out, option.first);
        out << ':';
        quote(out, option.second);
    }
    out << "},\"workload\":{\"width\":" << r.input.width() << ",\"height\":" << r.input.height()
        << ",\"pixels\":" << r.input.pixels().size()
        << ",\"raster_id\":\"" << FixtureFiles::hex_id(domain::raster_id(r.input)) << '"';
    if (r.experiment_id) out << ",\"experiment_id\":\"" << FixtureFiles::hex_id(*r.experiment_id) << '"';
    if (r.requested.count("--synthetic")) {
        out << ",\"generator\":\"matrix.v1\"";
        if (r.requested.at("--synthetic") == "constant" && !r.requested.count("--intensity")) {
            out << ",\"default_intensity\":0";
        }
    }
    out << "},\"comparison\":{\"reference\":\"cpu-serial\",\"status\":\""
        << (r.device ? "passed" : "reference") << "\"},\"effective\":{\"backend\":";
    quote(out, r.backend);
    out << ",\"device\":";
    const bool optimized = r.backend == "cuda-optimized";
    if (r.device) {
        const auto& d = *r.device;
        device_json(out, d);
        const auto& m = d.memory;
        if (optimized) {
            out << ",\"policy\":\"optimized.v1\",\"aggregation\":\"per-kernel\""
                << ",\"chunks\":" << d.chunks << ",\"chunk_rows_limit\":";
            if (m.chunk_rows) out << m.chunk_rows;
            else out << "null";
            out << ",\"reused_slots\":" << d.reused_slots
                << ",\"reserved_device_bytes\":" << d.reserved_bytes
                << ",\"pinned_staging_bytes\":" << d.staging_bytes
                << ",\"overlap_requested\":" << m.overlap << ",\"overlap_observed\":null";
        } else {
            out << ",\"policy\":\"naive.v1\",\"aggregation\":\""
                << (r.command == "generate" ? "none" : "global-atomics") << '"';
        }
        out << ",\"transfer\":\"" << (m.asynchronous ? "asynchronous" : "synchronous")
            << "\",\"host_memory\":\"" << (m.pinned ? "pinned" : "pageable")
            << "\",\"streams\":" << m.streams << ",\"buffer_reuse\":" << m.reuse;
        const auto& times = d.timings;
        out << ",\"timing_ms\":{\"compute_path_wall\":" << times.compute_path_ms
            << ",\"allocation_wall\":" << times.allocation_ms
            << ",\"h2d_event_sum\":" << times.upload_ms
            << ",\"kernel_event_sum\":" << times.kernels_ms
            << ",\"d2h_event_sum\":" << times.download_ms << '}';
    } else {
        out << "null";
    }
    out << ",\"kernels\":[";
    if (r.device) {
        for (std::size_t i = 0; i < r.device->launches.size(); ++i) {
            if (i) out << ',';
            launch_json(out, r.device->launches[i], optimized);
        }
    }
    out << "]}}\n";
    return out.str();
}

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

std::string ReportWriter::render(const domain::FidelityResult& r, ReportFormat format) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.exceptions(std::ios::failbit | std::ios::badbit);
    const auto& m = r.manifest;
    const auto& c = r.counts;
    const auto id = FixtureFiles::hex_id(m.experiment_id());
    if (format == ReportFormat::json) {
        out << std::setprecision(std::numeric_limits<double>::max_digits10)
            << "{\"schema\":\"steganocuda.fidelity.v1\",\"status\":\"" << label(r.status)
            << "\",\"experiment_id\":\"" << id << "\",\"backend\":";
        quote(out, r.backend);
        out << ",\"observed_id\":\"" << FixtureFiles::hex_id(r.observed_id)
            << "\",\"pixels\":" << m.width * m.height << ",\"bit_count\":" << m.bit_count
            << ",\"requested_rate_bpp\":" << m.config.rate_text()
            << ",\"effective_rate_bpp\":" << r.effective_rate_bpp
            << ",\"bit_errors\":" << c.bit_errors << ",\"ber_status\":\""
            << (r.ber ? "ok" : "not_applicable") << "\",\"ber\":";
        number(out, r.ber);
        out << ",\"unexpected_pixels\":" << c.unexpected_pixels
            << ",\"changed_pixels\":" << c.changed_pixels
            << ",\"changed_fraction\":" << r.changed_fraction
            << ",\"max_abs_difference\":" << c.max_abs_difference
            << ",\"squared_error_sum\":" << c.squared_error_sum << ",\"mse\":" << r.mse
            << ",\"psnr_status\":\"" << (r.psnr_db ? "ok" : "infinite") << "\",\"psnr_db\":";
        number(out, r.psnr_db);
        out << "}\n";
    } else {
        out << std::setprecision(10) << "Experiment " << id << "  " << r.backend
            << "  " << label(r.status) << "\nRequested bpp=" << m.config.rate_text()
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
    }
    return out.str();
}

void ReportWriter::write(const std::filesystem::path& path, std::string_view report) {
    write_new(path, report);
}

} // namespace stegano::io
