#include "stegano/statistics/statistics_interpreter.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace stegano::statistics {

domain::FidelityResult StatisticsInterpreter::interpret_fidelity(
    const domain::FixtureManifest& manifest, std::string backend, std::uint64_t observed_id,
    domain::RawFidelity raw) {
    using domain::FidelityStatus;
    manifest.validate();
    const auto n = manifest.width * manifest.height;
    const auto peak = raw.max_abs_difference;
    if (raw.bit_errors > manifest.bit_count || raw.bit_errors > raw.unexpected_pixels ||
        raw.unexpected_pixels > n || raw.changed_pixels > n || peak > 255 ||
        (raw.changed_pixels == 0) != (peak == 0) ||
        (peak != 0 && raw.squared_error_sum < peak * peak + raw.changed_pixels - 1) ||
        raw.squared_error_sum > raw.changed_pixels * peak * peak) {
        throw std::invalid_argument("inconsistent fidelity counts");
    }
    if (raw.unexpected_pixels == 0 && (raw.changed_pixels > manifest.bit_count || peak > 1)) {
        throw std::invalid_argument("an exact trial cannot exceed the selected-pixel change bounds");
    }
    if ((observed_id == manifest.fixture_id) != (raw.unexpected_pixels == 0)) {
        throw std::invalid_argument("manifest fingerprint conflicts with trial replay");
    }
    auto status = FidelityStatus::ok;
    if (raw.bit_errors != 0) {
        status = FidelityStatus::recovery_mismatch;
    } else if (raw.unexpected_pixels != 0) {
        status = FidelityStatus::fixture_mismatch;
    }

    std::optional<double> ber;
    if (manifest.bit_count != 0) {
        ber = static_cast<double>(raw.bit_errors) / static_cast<double>(manifest.bit_count);
    }
    const auto pixels = static_cast<double>(n);
    const auto rate = static_cast<double>(manifest.bit_count) / pixels;
    const auto fraction = static_cast<double>(raw.changed_pixels) / pixels;
    const auto mse = static_cast<double>(raw.squared_error_sum) / pixels;
    std::optional<double> psnr;
    if (mse != 0) {
        psnr = 10.0 * std::log10(65025.0 / mse);
    }
    return {manifest, std::move(backend), observed_id, raw, status, rate, ber, fraction, mse, psnr};
}

} // namespace stegano::statistics
