#pragma once

#include "stegano/domain/fixture.hpp"

#include <filesystem>
#include <string>

namespace stegano::io {

class FixtureFiles {
public:
    static std::string hex_id(std::uint64_t value);
    static std::string manifest_json(const domain::FixtureManifest& manifest);
    static domain::FixtureManifest read_manifest(const std::filesystem::path& path);
    static void save(const std::filesystem::path& image_path,
                     const std::filesystem::path& manifest_path,
                     const domain::GeneratedFixture& fixture);
};

} // namespace stegano::io
