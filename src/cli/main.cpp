#include "options.hpp"
#include "benchmark.hpp"
#include "stegano/application/analysis_service.hpp"
#include "stegano/application/fixture_service.hpp"
#include "stegano/domain/matrix.hpp"
#include "stegano/io/fixture_files.hpp"
#include "stegano/io/pgm_codec.hpp"
#include "stegano/io/report_writer.hpp"

#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

using namespace stegano;
using cli::Options;
using compute::IComputeBackend;

// Diagnostics go to stderr so Python can read a complete JSON document from stdout. The notebook
// shows the specific error on the first line and omits the usage text.
int usage_error(std::string_view message) {
    std::cerr << "steganocuda: " << message << "\n\n" << cli::usage();
    return 2;
}

void emit(std::string_view report, const std::string& output = {}) {
    // File output is explicit. With an empty path the response goes to the caller through stdout
    // and leaves the working directory unchanged.
    if (!output.empty()) {
        io::ReportWriter::write(output, report);
    } else if (!(std::cout << report << std::flush)) {
        throw std::runtime_error("cannot write report to stdout");
    }
}

// Create the optional sidecar only after computation and CPU agreement.
// Roll it back if another exclusive output (including an alias) fails.
template<class Publish>
void publish(Options& opts, const IComputeBackend& backend,
             const domain::Image& image, std::optional<std::uint64_t> experiment,
             std::string_view outcome, Publish write_result) {
    if (opts.execution_output.empty()) {
        write_result();
        return;
    }
    const io::ExecutionReport report{opts.command, backend.name(), opts.requested, backend.device_run(),
                                     image, experiment, outcome, opts.measurements(), backend.cpu_run()};
    io::ReportWriter::write(opts.execution_output, io::ReportWriter::render(report));
    try {
        write_result();
    } catch (...) {
        std::filesystem::remove(opts.execution_output);
        throw;
    }
}

// Preserve deterministic scientific JSON and fixture manifests. Timing is
// published in the execution record and appended to human-readable output.
std::string timing_text(const Options& opts, const IComputeBackend& backend) {
    if (!opts.performance || opts.format != io::ReportFormat::text) return {};
    return io::ReportWriter::performance_text(*opts.performance, backend.device_run());
}

int analyze(Options& opts, IComputeBackend& backend, const domain::Image& image) {
    // The service completes the counts and checks agreement before publishing. The effective
    // launch grids are now known.
    const auto result = application::AnalysisService::analyze(image, backend, opts.measurements());
    if (opts.inline_analysis) {
        emit(io::ReportWriter::single_analysis(result, opts.input, backend.device_run(), backend.cpu_run()));
        return 0;
    }
    // Experiments retain separate result and execution schemas so that correctness comparisons
    // are independent of machine timings.
    publish(opts, backend, image, std::nullopt, "ok", [&] {
        emit(io::ReportWriter::render(result, opts.input, opts.format) + timing_text(opts, backend),
             opts.output);
    });
    return 0;
}

int generate(Options& opts, IComputeBackend& backend, const domain::Image& image) {
    // Controlled experiments generate a test image and a manifest with the seed and identifiers.
    // An ordinary image analysis skips this step.
    const auto data = application::FixtureService::generate(image, opts.trial, backend, opts.measurements());
    const auto id = data.manifest.experiment_id();
    publish(opts, backend, image, id, "ok", [&] {
        io::FixtureFiles::save(opts.output, opts.manifest, data);
    });
    if (opts.format == io::ReportFormat::json) {
        emit(io::FixtureFiles::manifest_json(data.manifest));
    } else {
        std::cout << "Generated " << io::FixtureFiles::hex_id(id)
                  << "  " << backend.name() << "  pixels=" << image.pixels().size()
                  << "  test bits=" << data.manifest.bit_count << "  seed=" << opts.trial.seed
                  << "  requested bpp=" << opts.trial.rate_text() << '\n'
                  << timing_text(opts, backend);
    }
    return 0;
}

domain::FidelityResult verify_reference(Options& opts, IComputeBackend& backend,
                                        const domain::Image& test) {
    try {
        const auto manifest = io::FixtureFiles::read_manifest(opts.manifest);
        const auto cover = io::PgmCodec::read(opts.cover);
        return application::FixtureService::verify(cover, test, manifest, backend, opts.measurements());
    } catch (const execution::InvalidLaunch&) {
        throw; // A bad launch is a usage error, not a bad reference.
    } catch (const std::invalid_argument& error) {
        throw std::runtime_error(std::string("invalid_reference: ") + error.what());
    }
}

int verify(Options& opts, IComputeBackend& backend, const domain::Image& test) {
    const auto result = verify_reference(opts, backend, test);
    publish(opts, backend, test, result.manifest.experiment_id(), io::fidelity_status(result.status), [&] {
        emit(io::ReportWriter::render(result, opts.format) + timing_text(opts, backend), opts.output);
    });
    return result.status == domain::FidelityStatus::ok ? 0 : 3;
}

int inspect(const Options& opts, const domain::Image& image) {
    if (opts.command == "copy") io::PgmCodec::write(opts.output, image);
    std::cout << "format=P5\nwidth=" << image.width() << "\nheight=" << image.height()
              << "\nmaxval=255\npixels=" << image.pixels().size() << '\n';
    return 0;
}

int run(int argc, char** argv) {
    // Entry point for the program running in the notebook runtime. Each request starts a process
    // with its own configuration. Later calls share no images or previous results.
    if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        std::cout << cli::usage();
        return 0;
    }

    Options opts;
    std::unique_ptr<IComputeBackend> backend;
    std::optional<domain::Image> synthetic;
    try {
        // The benchmark command expands a campaign. The driver invokes the private __point
        // command for a single point in that campaign.
        if (argc >= 2 && std::string_view(argv[1]) == "benchmark") {
            return cli::benchmark(argc, argv);
        }
        if (argc >= 2 && std::string_view(argv[1]) == "__point") {
            return cli::benchmark_point(cli::read_flags(argc, argv));
        }
        // Select one backend for the command. The codec alone handles info and copy. In batch
        // mode each worker creates the backend for its device.
        opts = cli::parse(argc, argv);
        if (opts.execution) backend = compute::make_backend(*opts.execution);
        if (opts.matrix) synthetic = domain::synthetic_matrix(*opts.matrix);
    } catch (const std::invalid_argument& error) {
        return usage_error(error.what());
    }

    if (opts.batch) {
        const auto result = application::BatchExecutor::run(*opts.batch, opts.jobs);
        emit(io::ReportWriter::batch(*opts.batch, opts.jobs, result, opts.requested, opts.format), opts.output);
        return result.ok() ? 0 : 3;
    }

    // Each remaining command operates on a single Image. Section 06c reads a temporary PGM. The
    // synthetic branch constructs repeatable inputs in memory for experiments.
    const auto image = synthetic ? std::move(*synthetic) : io::PgmCodec::read(opts.input);
    if (!backend) return inspect(opts, image);
    if (opts.command == "analyze") return analyze(opts, *backend, image);
    if (opts.command == "generate") return generate(opts, *backend, image);
    return verify(opts, *backend, image);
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
