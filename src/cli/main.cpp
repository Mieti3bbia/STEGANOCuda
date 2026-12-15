#include "stegano/io/pgm_codec.hpp"

#include <exception>
#include <filesystem>
#include <iostream>
#include <string_view>

namespace {

constexpr std::string_view usage =
    "Usage:\n"
    "  steganocuda info --input FILE\n"
    "  steganocuda copy --input FILE --output NEW_FILE\n"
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
    if (command != "info" && command != "copy") {
        return usage_error("unknown command");
    }

    std::filesystem::path input;
    std::filesystem::path output;
    for (int i = 2; i < argc; i += 2) {
        const std::string_view option = argv[i];
        if (option != "--input" && !(command == "copy" && option == "--output")) {
            return usage_error("unsupported option");
        }
        auto& path = option == "--input" ? input : output;
        if (!path.empty()) {
            return usage_error("duplicate option");
        }
        if (i + 1 == argc || argv[i + 1][0] == '\0' ||
            std::string_view(argv[i + 1]).substr(0, 2) == "--") {
            return usage_error("expected a file path");
        }
        path = argv[i + 1];
    }
    if (input.empty() || (command == "copy" && output.empty())) {
        return usage_error("missing required file path");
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
