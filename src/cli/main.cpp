#include "stegano/application/analysis_service.hpp"
#include "stegano/io/pgm_codec.hpp"
#include "stegano/io/report_writer.hpp"

#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {

constexpr std::string_view usage =
    "Usage:\n"
    "  steganocuda info --input FILE\n"
    "  steganocuda copy --input FILE --output NEW_FILE\n"
    "  steganocuda analyze --input FILE [--backend cpu|cpu-serial]\n"
    "                      [--format text|json] [--output NEW_FILE]\n"
    "\nAnalysis defaults to text on stdout or JSON with --output.\n"
    "\nRead one binary PGM (P5, maxval 255). Copy preserves all pixels and\n"
    "writes a canonical header. Existing files are never overwritten.\n";

int usage_error(std::string_view message) {
    std::cerr << "steganocuda: " << message << "\n\n" << usage;
    return 2;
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
    const bool analyze = command == "analyze";
    if (command != "info" && command != "copy" && !analyze) {
        return usage_error("unknown command");
    }

    std::string_view input, output, backend_name, format;
    for (int i = 2; i < argc; i += 2) {
        const std::string_view option = argv[i];
        std::string_view* value = nullptr;
        if (option == "--input") {
            value = &input;
        } else if (option == "--output" && command != "info") {
            value = &output;
        } else if (analyze && option == "--backend") {
            value = &backend_name;
        } else if (analyze && option == "--format") {
            value = &format;
        } else {
            return usage_error("unsupported option");
        }
        if (!value->empty()) {
            return usage_error("duplicate option");
        }
        if (i + 1 == argc || argv[i + 1][0] == '\0' ||
            std::string_view(argv[i + 1]).substr(0, 2) == "--") {
            return usage_error("expected an option value");
        }
        *value = argv[i + 1];
    }
    if (input.empty() || (command == "copy" && output.empty())) {
        return usage_error("missing required file path");
    }

    if (analyze) {
        using namespace stegano;
        if (format.empty()) {
            format = output.empty() ? "text" : "json";
        }
        if (format != "text" && format != "json") {
            return usage_error("select text or json for --format");
        }
        std::unique_ptr<compute::IComputeBackend> backend;
        try {
            backend = compute::make_backend(backend_name.empty() ? "cpu" : backend_name);
        } catch (const std::invalid_argument& error) {
            return usage_error(error.what());
        }
        const auto image = io::PgmCodec::read(input);
        const auto result = application::AnalysisService::analyze(image, *backend);
        const auto style = format == "json" ? io::ReportFormat::json : io::ReportFormat::text;
        const auto report = io::ReportWriter::render(result, input, style);
        if (output.empty()) {
            if (!(std::cout << report << std::flush)) {
                throw std::runtime_error("cannot write analysis report to stdout");
            }
        } else {
            io::ReportWriter::write(output, report);
        }
        return 0;
    }

    const auto image = stegano::io::PgmCodec::read(input);
    if (command == "copy") {
        stegano::io::PgmCodec::write(output, image);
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
