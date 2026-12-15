#include "stegano/application/analysis_service.hpp"
#include "stegano/application/fixture_service.hpp"
#include "stegano/io/fixture_files.hpp"
#include "stegano/io/pgm_codec.hpp"
#include "stegano/io/report_writer.hpp"

#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {

using namespace stegano;

constexpr std::string_view usage =
    "Usage:\n"
    "  steganocuda info --input FILE\n"
    "  steganocuda copy --input FILE --output NEW_FILE\n"
    "  steganocuda analyze --input FILE [--backend cpu] [--format text|json] [--output NEW_FILE]\n"
    "  steganocuda generate --input COVER --output NEW_PGM --manifest NEW_JSON\n"
    "                       --rate BPP --seed UINT32 [--backend cpu] [--format text|json]\n"
    "  steganocuda verify --cover COVER --input TEST --manifest JSON\n"
    "                     [--backend cpu] [--format text|json] [--output NEW_FILE]\n"
    "\nRead one binary PGM (P5, maxval 255). Copy preserves all pixels and\n"
    "writes a canonical header. Existing files are never overwritten.\n"
    "Analysis and verification default to text on stdout or JSON with --output.\n"
    "Backend cpu (alias cpu-serial) runs sequentially. Generation uses only\n"
    "synthetic test bits. Rates range from 0 (clean control) to 1 bit/pixel.\n";

int usage_error(std::string_view message) {
    std::cerr << "steganocuda: " << message << "\n\n" << usage;
    return 2;
}

struct Options {
    std::string_view input, output, backend, format, manifest, cover, rate, seed;
};

Options parse(std::string_view command, int argc, char** argv) {
    const bool generate = command == "generate";
    const bool verify = command == "verify";
    const bool compute = generate || verify || command == "analyze";
    if (!compute && command != "info" && command != "copy") {
        throw std::invalid_argument("unknown command");
    }

    Options opts;
    for (int i = 2; i < argc; i += 2) {
        const std::string_view option = argv[i];
        std::string_view* value = nullptr;
        if (option == "--input") {
            value = &opts.input;
        } else if (option == "--output" && command != "info") {
            value = &opts.output;
        } else if (compute && option == "--backend") {
            value = &opts.backend;
        } else if (compute && option == "--format") {
            value = &opts.format;
        } else if ((generate || verify) && option == "--manifest") {
            value = &opts.manifest;
        } else if (generate && option == "--rate") {
            value = &opts.rate;
        } else if (generate && option == "--seed") {
            value = &opts.seed;
        } else if (verify && option == "--cover") {
            value = &opts.cover;
        } else {
            throw std::invalid_argument("unsupported option");
        }
        if (!value->empty()) {
            throw std::invalid_argument("duplicate option");
        }
        if (i + 1 == argc || argv[i + 1][0] == '\0' ||
            std::string_view(argv[i + 1]).substr(0, 2) == "--") {
            throw std::invalid_argument("expected an option value");
        }
        *value = argv[i + 1];
    }
    if (opts.input.empty() || ((command == "copy" || generate) && opts.output.empty()) ||
        ((generate || verify) && opts.manifest.empty()) || (verify && opts.cover.empty())) {
        throw std::invalid_argument("missing required file path");
    }
    if (generate && (opts.rate.empty() || opts.seed.empty())) {
        throw std::invalid_argument("generation requires --rate and --seed");
    }
    if (compute && opts.backend.empty()) {
        opts.backend = "cpu";
    }
    if (opts.format.empty()) {
        opts.format = generate || opts.output.empty() ? "text" : "json";
    }
    if (opts.format != "text" && opts.format != "json") {
        throw std::invalid_argument("select text or json for --format");
    }
    return opts;
}

void emit(std::string_view report, std::string_view output = {}) {
    if (!output.empty()) {
        io::ReportWriter::write(output, report);
    } else if (!(std::cout << report << std::flush)) {
        throw std::runtime_error("cannot write report to stdout");
    }
}

domain::FidelityResult verify(const Options& opts, compute::IComputeBackend& backend) {
    try {
        const auto manifest = io::FixtureFiles::read_manifest(opts.manifest);
        const auto cover = io::PgmCodec::read(opts.cover);
        const auto test = io::PgmCodec::read(opts.input);
        return application::FixtureService::verify(cover, test, manifest, backend);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("invalid_reference: ") + e.what());
    }
}

int run(int argc, char** argv) {
    if (argc < 2) {
        return usage_error("missing command");
    }
    const std::string_view command = argv[1];
    if (argc == 2 && (command == "--help" || command == "-h")) {
        std::cout << usage;
        return 0;
    }

    Options opts;
    std::unique_ptr<compute::IComputeBackend> backend;
    domain::FixtureConfig config{};
    try {
        opts = parse(command, argc, argv);
        if (!opts.backend.empty()) {
            backend = compute::make_backend(opts.backend);
        }
        if (command == "generate") {
            config = domain::FixtureConfig::parse(opts.rate, opts.seed);
        }
    } catch (const std::invalid_argument& error) {
        return usage_error(error.what());
    }

    const auto style = opts.format == "json" ? io::ReportFormat::json : io::ReportFormat::text;
    if (command == "verify") {
        const auto result = verify(opts, *backend);
        emit(io::ReportWriter::render(result, style), opts.output);
        return result.status == domain::FidelityStatus::ok ? 0 : 3;
    }

    const auto image = io::PgmCodec::read(opts.input);
    if (command == "generate") {
        const auto data = application::FixtureService::generate(image, config, *backend);
        io::FixtureFiles::save(opts.output, opts.manifest, data);
        if (style == io::ReportFormat::json) {
            emit(io::FixtureFiles::manifest_json(data.manifest));
        } else {
            std::cout << "Generated " << io::FixtureFiles::hex_id(data.manifest.experiment_id())
                      << "  " << backend->name() << "  pixels=" << image.pixels().size()
                      << "  test bits=" << data.manifest.bit_count << "  seed=" << config.seed
                      << "  requested bpp=" << config.rate_text() << '\n';
        }
        return 0;
    }
    if (command == "analyze") {
        const auto result = application::AnalysisService::analyze(image, *backend);
        emit(io::ReportWriter::render(result, opts.input, style), opts.output);
        return 0;
    }
    if (command == "copy") {
        io::PgmCodec::write(opts.output, image);
    }
    std::cout << "format=P5\nwidth=" << image.width() << "\nheight=" << image.height()
              << "\nmaxval=255\npixels=" << image.pixels().size() << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "steganocuda: " << error.what() << '\n';
        return 1;
    }
}
