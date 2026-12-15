#include "check.hpp"
#include "stegano/application/fixture_service.hpp"
#include "stegano/compute/cpu_serial_backend.hpp"
#include "stegano/io/fixture_files.hpp"
#include "stegano/io/pgm_codec.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
using namespace stegano;
using application::FixtureService;
using io::FixtureFiles;

namespace {

void write_test_file(const fs::path& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    out.close();
    test::check(out.good(), "could not prepare test input");
}

void check_schema(const fs::path& path, const domain::FixtureManifest& m) {
    const auto json = FixtureFiles::manifest_json(m);
    const auto reject = [&](const std::string& text) {
        write_test_file(path, text);
        test::expect_error<std::invalid_argument>("invalid manifest accepted", [&] {
            FixtureFiles::read_manifest(path);
        });
    };
    const auto replace = [&](const std::string& field, const std::string& value) {
        auto changed = json;
        changed.replace(changed.find(field), field.size(), value);
        reject(changed);
    };
    reject("");
    reject("{}");
    reject(json.substr(0, json.size() - 3));
    reject(json + "{}");
    reject(json + std::string(1, '\0'));
    reject("{\"seed\": 42," + json.substr(1));
    replace("fixture.v1", "fixture.v2");
    replace("mt19937_64-subset-v1", "unknown");
    replace("cover_id", "missing");
    replace("\"width\": 3", "\"width\": 0");
    replace("\"width\": 3", "\"width\": 18446744073709551616");
    replace("\"height\": 2", "\"height\": 02");
    replace("0.5", "0.51"); // Same rounded count, different experiment.
    replace("0.5", "1.5");
    replace("\"seed\": 42", "\"seed\": 43");
    replace("\"seed\": 42", "\"seed\": \"42\"");
    replace("\"bit_count\": 3", "\"bit_count\": 2");
    replace("048c64710080ece6", "048c64710080ece7");
    replace("fda058207e480b4d", "fda058207e480b4g");
    replace("2637aeaf7265bf9e", "0000000000000000");
    write_test_file(path, json + std::string(4096, ' '));
    test::expect_error<std::runtime_error>("manifest bound", [&] {
        FixtureFiles::read_manifest(path);
    });

    // Order and JSON whitespace are immaterial.
    auto reordered = json;
    const auto pos = reordered.find("\"seed\": 42,");
    reordered.erase(pos, 11);
    reordered.insert(1, "\r\n\t\"seed\":42,");
    write_test_file(path, reordered);
    test::check(FixtureFiles::manifest_json(FixtureFiles::read_manifest(path)) == json,
                "reordered manifest");
}

} // namespace

int main() try {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path dir = "experiment test " + std::to_string(stamp);
    test::check(fs::create_directory(dir), "could not isolate test files");
    const auto image_path = dir / "test.pgm";
    const auto metadata = dir / "test.json";
    const auto malformed = dir / "malformed.json";
    compute::CpuSerialBackend backend;
    const domain::Image cover(3, 2, {10, 35, 0, 32, 255, 13});
    const auto fixture = FixtureService::generate(
        cover, domain::FixtureConfig::parse("0.5", "42"), backend);

    test::expect_error<std::runtime_error>("missing manifest", [&] {
        FixtureFiles::read_manifest(metadata);
    });
    test::expect_error<std::invalid_argument>("same output", [&] {
        FixtureFiles::save(image_path, image_path, fixture);
    });
    test::expect_error<std::system_error>("manifest creation failed", [&] {
        FixtureFiles::save(image_path, dir / "absent" / "test.json", fixture);
    });
    test::check(!fs::exists(image_path), "partial fixture left after failed manifest write");
    FixtureFiles::save(image_path, metadata, fixture);
    const auto saved = io::PgmCodec::read(image_path);
    const auto manifest = FixtureFiles::read_manifest(metadata);
    test::check(saved.pixels() == fixture.image.pixels() &&
                FixtureService::verify(cover, saved, manifest, backend).ber == 0,
                "verify reloaded fixture");
    check_schema(malformed, manifest);
    fs::remove(malformed);
    fs::remove(image_path);
    fs::remove(metadata);
    fs::remove(dir);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
