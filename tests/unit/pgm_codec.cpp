#include "check.hpp"
#include "stegano/io/pgm_codec.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <string>
#include <system_error>

namespace fs = std::filesystem;
using stegano::domain::Image;
using stegano::io::PgmCodec;

namespace {

void put(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    out << bytes;
    out.close();
    test::check(out.good(), "could not prepare test input");
}

std::string get(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    test::check(in.good(), "could not open test file");
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void check_round_trip(const fs::path& input, const fs::path& output) {
    const std::string header = "P5\r\n# dimensions\r\n3\t# width\n2\v\f255# last comment\n";
    const std::string raster("\n#\0 \xff\r", 6);
    put(input, header + raster);
    const auto image = PgmCodec::read(input);
    test::check(image.width() == 3 && image.height() == 2, "wrong header");
    test::check(image.pixels() == Image::Pixels{10, 35, 0, 32, 255, 13}, "wrong samples");
    PgmCodec::write(output, image);
    test::check(get(output) == "P5\n3 2\n255\n" + raster, "canonical output");
    const auto reloaded = PgmCodec::read(output);
    test::check(reloaded.width() == 3 && reloaded.height() == 2 &&
                reloaded.pixels() == image.pixels(), "round-trip mismatch");

    test::expect_error<std::system_error>("existing output", [&] {
        PgmCodec::write(output, Image(1, 1, {0}));
    });
    test::check(get(output) == "P5\n3 2\n255\n" + raster, "existing output changed");
    test::check(get(input) == header + raster, "original changed");
    test::expect_error<std::system_error>("missing parent", [&] {
        PgmCodec::write(input / "child.pgm", image);
    });
}

void check_patterns(const fs::path& dir) {
    const auto round_trip = [&dir](const std::string& name, const Image& original) {
        const auto path = dir / (name + ".pgm");
        PgmCodec::write(path, original);
        const auto decoded = PgmCodec::read(path);
        test::check(decoded.width() == original.width() && decoded.height() == original.height() &&
                    decoded.pixels() == original.pixels(), name + " round-trip mismatch");
        fs::remove(path);
    };

    round_trip("constant", Image(3, 3, Image::Pixels(9, 127)));
    round_trip("checkerboard", Image(3, 3, {0, 255, 0, 255, 0, 255, 0, 255, 0}));
    // Low bytes of the first nine std::mt19937 outputs with seed 42.
    round_trip("texture", Image(3, 3, {102, 179, 92, 14, 106, 71, 188, 20, 102}));
    Image::Pixels ramp(256);
    std::iota(ramp.begin(), ramp.end(), 0);
    round_trip("gradient", Image(16, 16, ramp));
}

void check_delimiters(const fs::path& input) {
    for (const char separator : std::string(" \t\r\n\v\f")) {
        put(input, std::string("P5 1 1 255") + separator + '#');
        test::check(PgmCodec::read(input).pixels().front() == 35, "hash as first pixel");
    }
    for (const auto* delimiter : {"\r", "\r\n", "\n"}) {
        put(input, std::string("P5\r\n1 1\r\n255") + delimiter + '\n');
        test::check(PgmCodec::read(input).pixels().front() == 10, "leading LF lost");
    }
    put(input, "P5 1 1 255  ");
    test::check(PgmCodec::read(input).pixels().front() == 32, "leading space lost");
}

void check_invalid(const fs::path& input) {
    for (const auto* bytes : {
             "", "P2 1 1 255 0", "P6 1 1 255 abc", " P5 1 1 255 a",
             "P51 1 255 a", "P5 1", "P5 #unterminated", "P5 -1 1 255 a",
             "P5 +1 1 255 a", "P5 1x 1 255 a", "P5 1 1 254 a", "P5 1 1 65535 ab",
             "P5 1 1 255", "P5 1 1 255a", "P5 1 1 255 ", "P5 1 2 255 a",
             "P5 1 1 255 a\n", "P5 1 1 255 aP5 1 1 255 b"}) {
        put(input, bytes);
        test::expect_error<std::runtime_error>(bytes, [&] { PgmCodec::read(input); });
    }
    for (const auto* bytes : {"P5 0 1 255 ", "P5 1 0 255 "}) {
        put(input, bytes);
        test::expect_error<std::invalid_argument>(bytes, [&] { PgmCodec::read(input); });
    }
    const auto limit = std::to_string(std::numeric_limits<std::size_t>::max());
    put(input, "P5 " + limit + "0 1 255 a");
    test::expect_error<std::overflow_error>("decimal overflow", [&] { PgmCodec::read(input); });
    put(input, "P5 " + limit + " 2 255 a");
    test::expect_error<std::overflow_error>("area overflow", [&] { PgmCodec::read(input); });
    put(input, "P5 " + limit + " 1 255 a");
    test::expect_error<std::runtime_error>("impossible raster extent", [&] { PgmCodec::read(input); });
}

} // namespace

int main() try {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path dir = "pgm-test-" + std::to_string(stamp);
    test::check(fs::create_directory(dir), "could not create isolated test directory");
    const auto input = dir / "input.pgm";
    const auto output = dir / "output.pgm";
    test::expect_error<std::runtime_error>("missing input", [&] { PgmCodec::read(input); });
    check_patterns(dir);
    check_round_trip(input, output);
    check_delimiters(input);
    check_invalid(input);
    fs::remove(input);
    fs::remove(output);
    fs::remove(dir);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
