#include "stegano/application/analysis_service.hpp"
#include "stegano/application/fixture_service.hpp"
#include "stegano/domain/matrix.hpp"
#include "stegano/io/fixture_files.hpp"
#include "stegano/io/pgm_codec.hpp"
#include "stegano/io/report_writer.hpp"

#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

using namespace stegano;

constexpr std::string_view usage =
    "Usage:\n"
    "  steganocuda info --input FILE\n"
    "  steganocuda copy --input FILE --output NEW_FILE\n"
    "  steganocuda analyze (--input FILE | --synthetic KIND --width W --height H)\n"
    "                      [--seed UINT32 | --intensity BYTE] [--output NEW_FILE]\n"
    "  steganocuda generate --input COVER --output NEW_PGM --manifest NEW_JSON\n"
    "                       --rate BPP --seed UINT32\n"
    "  steganocuda verify --cover COVER --input TEST --manifest JSON [--output NEW_FILE]\n"
    "Compute options: [--format text|json] [--execution-output NEW_JSON]\n"
    "  [--backend cpu|cpu-serial"
#ifdef STEGANO_CUDA
    "|cuda-naive|cuda-optimized]\n"
    "CUDA: [--device ID] [--geometry 1d|2d] [--grid-mode auto|manual|hybrid]\n"
    "  [--threads-per-block T | --warps-per-block P | --block-dim X[,Y[,1]]]\n"
    "  [--num-blocks G | --grid-dim X[,Y[,1]] | --grid-limit L]\n"
    "  Hybrid uses a 1D limit or one auto axis in 2D. Prefix launch options with\n"
    "  histogram-, rs-, fixture- or fidelity- for kernel-specific overrides.\n"
    "CUDA optimized only (merge- sets separate 1D partial histogram merge geometry):\n"
    "  [--traversal stride --elements-per-thread E | --traversal tiled --tile-width W --tile-height H]\n"
    "  Histogram: [--aggregation-strategy global|warp|block|partial] [--memory-strategy global|shared]\n"
    "  Shared histogram: [--partial-histograms P] [--padding N]\n"
    "  RS and fidelity: [--reduction-strategy thread|shared|shuffle]\n"
    "  [--subgroup-size 2|4|8|16|32] [--shared-memory-bytes N]\n"
    "  [--host-memory pageable|pinned] [--transfer-strategy sync|async] [--buffer-reuse on|off]\n"
    "  [--streams 1..32] [--chunk-rows R] [--overlap on|off]. Async requires pinned memory.\n"
#else
    "] (CPU-only build)\n"
#endif
    "Synthetic: uniform, binary and skewed require --seed. Constant accepts\n"
    "  --intensity 0..255. Gradient and checkerboard need no further options.\n"
    "\nRead one binary PGM (P5, maxval 255). Copy preserves all pixels and\n"
    "writes a canonical header. Existing files are never overwritten.\n"
    "Analysis and verification default to text on stdout or JSON with --output.\n"
    "Generation uses only synthetic test bits at rates from 0 to 1 bit/pixel.\n";

int usage_error(std::string_view message) {
    std::cerr << "steganocuda: " << message << "\n\n" << usage;
    return 2;
}

struct Options {
    execution::Options requested;
    std::string input, output, manifest, cover, execution_output;
    io::ReportFormat format{io::ReportFormat::text};
    std::optional<domain::MatrixConfig> matrix;
    domain::FixtureConfig trial{};
    execution::ExecutionConfig execution;
};

Options parse(std::string_view command, int argc, char** argv) {
    using execution::Operation;
    using execution::unsigned_value;
    const bool generate = command == "generate";
    const bool verify = command == "verify";
    const bool compute = generate || verify || command == "analyze";
    if (!compute && command != "info" && command != "copy") {
        throw std::invalid_argument("unknown command");
    }

    Options opts;
    for (int i = 2; i < argc; i += 2) {
        const std::string option = argv[i];
        if (option.compare(0, 2, "--") != 0 || i + 1 == argc || argv[i + 1][0] == '\0' ||
            std::string_view(argv[i + 1]).substr(0, 2) == "--") {
            throw std::invalid_argument("expected an option and value at " + option);
        }
        if (!opts.requested.emplace(option, argv[i + 1]).second) {
            throw std::invalid_argument("duplicate option " + option);
        }
    }

    // Keep the command line intact for the execution report. Consume file
    // and experiment options here, leaving only backend settings for parse_config.
    auto pending = opts.requested;
    const auto take = [&](const char* key, bool required = false) {
        auto node = pending.extract(key);
        if (node.empty() && required) {
            throw std::invalid_argument(std::string("missing ") + key);
        }
        return node.empty() ? std::string{} : std::move(node.mapped());
    };

    if (command == "analyze" && pending.count("--synthetic")) {
        if (pending.count("--input")) throw std::invalid_argument("select one image source");
        domain::MatrixConfig m;
        m.distribution = take("--synthetic");
        constexpr auto max = std::numeric_limits<std::size_t>::max();
        m.width = static_cast<std::size_t>(unsigned_value(take("--width", true), "--width", max));
        m.height = static_cast<std::size_t>(unsigned_value(take("--height", true), "--height", max));
        if (pending.count("--seed")) {
            m.seed = static_cast<std::uint32_t>(unsigned_value(take("--seed"), "--seed", UINT32_MAX, true));
        }
        if (pending.count("--intensity")) {
            m.intensity = static_cast<std::uint8_t>(
                unsigned_value(take("--intensity"), "--intensity", 255, true));
        }
        opts.matrix = m;
        opts.input = "synthetic-" + m.distribution;
    } else {
        opts.input = take("--input", true);
    }
    if (command != "info") opts.output = take("--output", generate || command == "copy");
    if (!compute) {
        if (!pending.empty()) throw std::invalid_argument("unsupported option " + pending.begin()->first);
        return opts;
    }
    if (generate || verify) opts.manifest = take("--manifest", true);
    if (generate) {
        opts.trial = domain::FixtureConfig::parse(take("--rate", true), take("--seed", true));
    }
    if (verify) opts.cover = take("--cover", true);
    opts.execution_output = take("--execution-output");
    auto format = take("--format");
    if (format.empty()) format = generate || opts.output.empty() ? "text" : "json";
    if (format != "text" && format != "json") {
        throw std::invalid_argument("select text or json for --format");
    }
    opts.format = format == "json" ? io::ReportFormat::json : io::ReportFormat::text;
    opts.execution = execution::parse_config(pending, generate ? Operation::generate :
                                                     verify ? Operation::verify : Operation::analyze);
    return opts;
}

void emit(std::string_view report, const std::string& output = {}) {
    if (!output.empty()) {
        io::ReportWriter::write(output, report);
    } else if (!(std::cout << report << std::flush)) {
        throw std::runtime_error("cannot write report to stdout");
    }
}

// Create the optional sidecar only after computation and CPU agreement.
// Roll it back if another exclusive output (including an alias) fails.
template<class Publish>
void publish(const Options& opts, std::string_view command, compute::IComputeBackend& backend,
             const domain::Image& image, std::optional<std::uint64_t> experiment,
             std::string_view outcome, Publish write_result) {
    if (opts.execution_output.empty()) {
        write_result();
        return;
    }
    const io::ExecutionReport report{command, backend.name(), opts.requested, backend.device_run(),
                                     image, experiment, outcome};
    io::ReportWriter::write(opts.execution_output, io::ReportWriter::render(report));
    try {
        write_result();
    } catch (...) {
        std::filesystem::remove(opts.execution_output);
        throw;
    }
}

int verify(const Options& opts, compute::IComputeBackend& backend) {
    const auto test = io::PgmCodec::read(opts.input);
    const auto result = [&] {
        try {
            const auto manifest = io::FixtureFiles::read_manifest(opts.manifest);
            const auto cover = io::PgmCodec::read(opts.cover);
            return application::FixtureService::verify(cover, test, manifest, backend);
        } catch (const execution::InvalidLaunch&) {
            throw;
        } catch (const std::invalid_argument& e) {
            throw std::runtime_error(std::string("invalid_reference: ") + e.what());
        }
    }();
    const auto status = result.status;
    const auto outcome = status == domain::FidelityStatus::ok ? "ok" :
        status == domain::FidelityStatus::recovery_mismatch ? "recovery_mismatch" : "fixture_mismatch";
    publish(opts, "verify", backend, test, result.manifest.experiment_id(), outcome, [&] {
        emit(io::ReportWriter::render(result, opts.format), opts.output);
    });
    return status == domain::FidelityStatus::ok ? 0 : 3;
}

int run(int argc, char** argv) {
    if (argc < 2) return usage_error("missing command");
    const std::string_view command = argv[1];
    if (argc == 2 && (command == "--help" || command == "-h")) {
        std::cout << usage;
        return 0;
    }

    Options opts;
    std::unique_ptr<compute::IComputeBackend> backend;
    std::optional<domain::Image> synthetic;
    try {
        opts = parse(command, argc, argv);
        if (command != "info" && command != "copy") backend = compute::make_backend(opts.execution);
        if (opts.matrix) synthetic = domain::synthetic_matrix(*opts.matrix);
    } catch (const std::invalid_argument& error) {
        return usage_error(error.what());
    }
    if (command == "verify") return verify(opts, *backend);

    const auto image = synthetic ? std::move(*synthetic) : io::PgmCodec::read(opts.input);
    if (command == "generate") {
        const auto data = application::FixtureService::generate(image, opts.trial, *backend);
        publish(opts, command, *backend, image, data.manifest.experiment_id(), "ok", [&] {
            io::FixtureFiles::save(opts.output, opts.manifest, data);
        });
        if (opts.format == io::ReportFormat::json) {
            emit(io::FixtureFiles::manifest_json(data.manifest));
        } else {
            std::cout << "Generated " << io::FixtureFiles::hex_id(data.manifest.experiment_id())
                      << "  " << backend->name() << "  pixels=" << image.pixels().size()
                      << "  test bits=" << data.manifest.bit_count << "  seed=" << opts.trial.seed
                      << "  requested bpp=" << opts.trial.rate_text() << '\n';
        }
        return 0;
    }
    if (command == "analyze") {
        // Entry point for the Colab image notebook. The selected backend
        // owns the work distribution. The CLI only publishes completed results.
        const auto result = application::AnalysisService::analyze(image, *backend);
        publish(opts, command, *backend, image, std::nullopt, "ok", [&] {
            emit(io::ReportWriter::render(result, opts.input, opts.format), opts.output);
        });
        return 0;
    }
    if (command == "copy") io::PgmCodec::write(opts.output, image);
    std::cout << "format=P5\nwidth=" << image.width() << "\nheight=" << image.height()
              << "\nmaxval=255\npixels=" << image.pixels().size() << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const stegano::execution::InvalidLaunch& error) {
        return usage_error(error.what());
    } catch (const std::exception& error) {
        std::cerr << "steganocuda: " << error.what() << '\n';
        return 1;
    }
}
