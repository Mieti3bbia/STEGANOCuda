#pragma once

#include "stegano/domain/image.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace stegano::domain {

// One bit per selected grayscale pixel. No caller-supplied bitstream.
struct FixtureConfig {
    static constexpr std::uint32_t scale = 1'000'000'000;
    std::uint32_t rate_units{};
    std::uint32_t seed{};

    static FixtureConfig parse(std::string_view rate, std::string_view seed);
    std::string rate_text() const;
    std::uint64_t bit_count(std::size_t pixels) const;
};

std::uint64_t raster_id(const Image& image);
std::size_t checked_fidelity_size(std::size_t width, std::size_t height);

struct FixtureManifest {
    static constexpr std::string_view schema = "steganocuda.fixture.v1";
    static constexpr std::string_view method = "mt19937_64-subset-v1";

    std::size_t width;
    std::size_t height;
    FixtureConfig config;
    std::uint64_t bit_count;
    std::uint64_t cover_id;
    std::uint64_t fixture_id;

    std::uint64_t experiment_id() const;
    void validate() const;
};

struct GeneratedFixture {
    Image image;
    FixtureManifest manifest;
};

struct RawFidelity {
    std::uint64_t bit_errors{};
    std::uint64_t unexpected_pixels{};
    std::uint64_t changed_pixels{};
    std::uint64_t squared_error_sum{};
    unsigned max_abs_difference{};
};

enum class FidelityStatus { ok, recovery_mismatch, fixture_mismatch };

struct FidelityResult {
    FixtureManifest manifest;
    std::string backend;
    std::uint64_t observed_id;
    RawFidelity counts;
    FidelityStatus status;
    double effective_rate_bpp;
    std::optional<double> ber;
    double changed_fraction;
    double mse;
    std::optional<double> psnr_db; // Absent for identical images (positive infinity).
};

} // namespace stegano::domain
