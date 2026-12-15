#include "stegano/domain/fixture.hpp"

#include <charconv>
#include <limits>
#include <stdexcept>

namespace stegano::domain {
namespace {

std::uint32_t decimal(std::string_view value, const char* error) {
    std::uint32_t n{};
    if (value.empty() || (value.size() > 1 && value.front() == '0')) {
        throw std::invalid_argument(error);
    }
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end) {
        throw std::invalid_argument(error);
    }
    return n;
}

// FNV-1a 64 for reproducible identity checks. No authentication is implied.
constexpr std::uint64_t offset_basis = 14695981039346656037ULL;

void mix(std::uint64_t& hash, std::uint8_t byte) {
    hash = (hash ^ byte) * 1099511628211ULL;
}

} // namespace

FixtureConfig FixtureConfig::parse(std::string_view rate, std::string_view seed) {
    constexpr auto error = "rate must be 0 to 1 bpp with up to 9 decimal places";
    if (rate.empty() || (rate.front() != '0' && rate.front() != '1') ||
        (rate.size() > 1 && (rate[1] != '.' || rate.size() < 3 || rate.size() > 11))) {
        throw std::invalid_argument(error);
    }
    std::uint32_t units = rate.front() == '1' ? scale : 0;
    auto place = scale;
    for (std::size_t i = 2; i < rate.size(); ++i) {
        if (rate[i] < '0' || rate[i] > '9') {
            throw std::invalid_argument(error);
        }
        place /= 10;
        units += static_cast<std::uint32_t>(rate[i] - '0') * place;
    }
    if (units > scale) {
        throw std::invalid_argument(error);
    }
    return {units, decimal(seed, "seed must be an unsigned 32-bit decimal integer")};
}

std::string FixtureConfig::rate_text() const {
    if (rate_units > scale) {
        throw std::invalid_argument("fixture rate exceeds capacity");
    }
    if (rate_units == 0 || rate_units == scale) {
        return rate_units == 0 ? "0" : "1";
    }
    auto digits = std::to_string(scale + rate_units).substr(1);
    digits.erase(digits.find_last_not_of('0') + 1);
    return "0." + digits;
}

std::uint64_t FixtureConfig::bit_count(std::size_t pixels) const {
    if (pixels == 0 || rate_units > scale) {
        throw std::invalid_argument("fixture rate exceeds capacity or image is empty");
    }
    const auto n = static_cast<std::uint64_t>(pixels);
    // Exact floor(N * rate), without overflowing or relying on floating point.
    const auto count = (n / scale) * rate_units + ((n % scale) * rate_units) / scale;
    if (rate_units != 0 && count == 0) {
        throw std::invalid_argument("positive rate selects no pixels, use 0 for a clean control");
    }
    return count;
}

std::uint64_t raster_id(const Image& image) {
    auto hash = offset_basis;
    for (auto sample : image.pixels()) {
        mix(hash, sample);
    }
    return hash;
}

std::uint64_t FixtureManifest::experiment_id() const {
    auto hash = offset_basis;
    const std::uint64_t values[] = {width, height, config.rate_units, config.seed,
                                    bit_count, cover_id, fixture_id};
    for (auto value : values) {
        for (int i = 0; i < 8; ++i) {
            mix(hash, static_cast<std::uint8_t>(value & 255));
            value >>= 8;
        }
    }
    return hash;
}

std::size_t checked_fidelity_size(std::size_t width, std::size_t height) {
    const auto pixels = Image::checked_pixel_count(width, height);
    if (pixels > std::numeric_limits<std::uint64_t>::max() / 65025) {
        throw std::overflow_error("image too large for exact squared-error accumulation");
    }
    return pixels;
}

void FixtureManifest::validate() const {
    if (config.bit_count(checked_fidelity_size(width, height)) != bit_count) {
        throw std::invalid_argument("manifest bit count does not match rate and dimensions");
    }
}

} // namespace stegano::domain
