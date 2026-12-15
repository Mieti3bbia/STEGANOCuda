#include "stegano/io/pgm_codec.hpp"

#include <cerrno>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace stegano::io {
namespace {

using domain::Image;

bool is_space(int c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

// A comment ends immediately before its line terminator. Leave that separator
// in the stream so it can also serve as the single delimiter before the raster.
int peek_header(std::istream& input) {
    int c = input.peek();
    if (c == '#') {
        do {
            input.get();
            c = input.peek();
        } while (c != '\n' && c != '\r' && c != std::char_traits<char>::eof());
    }
    return c;
}

std::size_t read_number(std::istream& input, const char* field) {
    if (!is_space(peek_header(input))) {
        throw std::runtime_error(std::string("missing separator before PGM ") + field);
    }
    do {
        input.get();
    } while (is_space(peek_header(input)));

    std::size_t value = 0;
    int c = input.peek();
    if (c < '0' || c > '9') {
        throw std::runtime_error(std::string("expected decimal PGM ") + field);
    }
    do {
        const auto digit = static_cast<std::size_t>(c - '0');
        if (value > (std::numeric_limits<std::size_t>::max() - digit) / 10) {
            throw std::overflow_error(std::string("PGM ") + field + " is too large");
        }
        value = value * 10 + digit;
        input.get();
        c = input.peek();
    } while (c >= '0' && c <= '9');
    return value;
}

} // namespace

domain::Image PgmCodec::read(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open input: " + path.string());
    }
    if (input.get() != 'P' || input.get() != '5') {
        throw std::runtime_error("expected binary PGM (P5)");
    }
    const auto width = read_number(input, "width");
    const auto height = read_number(input, "height");
    const auto count = Image::checked_pixel_count(width, height);
    if (read_number(input, "maxval") != 255) {
        throw std::runtime_error("PGM maxval must be 255");
    }
    if (!is_space(peek_header(input))) {
        throw std::runtime_error("missing PGM raster delimiter");
    }
    const int delimiter = input.get();

    // Validate the file extent before allocating from untrusted dimensions.
    const auto start = input.tellg();
    input.seekg(0, std::ios::end);
    const auto end = input.tellg();
    if (!input || start == std::streampos(-1) || end < start) {
        throw std::runtime_error("cannot determine PGM raster length");
    }
    auto remaining = static_cast<std::uintmax_t>(end - start);
    if (!input.seekg(start)) {
        throw std::runtime_error("cannot seek to the PGM raster");
    }
    // Accept CRLF only if LF is an extra byte. With an exact length, even
    // a leading LF, space or '#' belongs to the raster.
    if (delimiter == '\r' && remaining > count && input.peek() == '\n') {
        input.get();
        --remaining;
    }
    if (remaining < count) {
        throw std::runtime_error("truncated PGM raster");
    }
    if (remaining > count) {
        throw std::runtime_error("trailing bytes after PGM raster");
    }
    if (count > Image::Pixels{}.max_size() ||
        count > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::length_error("PGM raster exceeds supported buffer size");
    }

    Image::Pixels pixels(count);
    if (!input.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(count))) {
        throw std::runtime_error("failed to read the full PGM raster");
    }
    if (input.peek() != std::char_traits<char>::eof() || input.bad()) {
        throw std::runtime_error("unexpected data or read error after PGM raster");
    }
    return Image(width, height, std::move(pixels));
}

void PgmCodec::write(const std::filesystem::path& path, const Image& image) {
    const auto& pixels = image.pixels();
    if (pixels.size() != Image::checked_pixel_count(image.width(), image.height())) {
        throw std::invalid_argument("cannot write an incomplete image");
    }
    const std::string header = "P5\n" + std::to_string(image.width()) + " " +
                               std::to_string(image.height()) + "\n255\n";

    // Exclusive create also protects aliases of the input without a check/open race.
#ifdef _WIN32
    std::FILE* output = _wfopen(path.c_str(), L"wbx");
#else
    std::FILE* output = std::fopen(path.c_str(), "wbx");
#endif
    if (!output) {
        const int error = errno;
        throw std::system_error(error, std::generic_category(), "cannot create output: " + path.string());
    }

    const bool complete = std::fwrite(header.data(), 1, header.size(), output) == header.size() &&
                          std::fwrite(pixels.data(), 1, pixels.size(), output) == pixels.size();
    if (std::fclose(output) != 0 || !complete) {
        std::error_code cleanup_error;
        std::filesystem::remove(path, cleanup_error);
        throw std::runtime_error("failed to write PGM output: " + path.string());
    }
}

} // namespace stegano::io
