#include "check.hpp"
#include "stegano/application/fixture_service.hpp"
#include "stegano/compute/cpu_serial_backend.hpp"

#include <iostream>
#include <limits>
#include <utility>

using namespace stegano::domain;
using stegano::application::FixtureService;

namespace {

void check_rates() {
    const auto parsed = FixtureConfig::parse("0.2900", "4294967295");
    test::check(parsed.rate_text() == "0.29" && parsed.seed == 4294967295U, "exact decimal");
    test::check(parsed.bit_count(100) == 29 && parsed.bit_count(101) == 29, "exact floor");
    test::check(FixtureConfig::parse("0.000000001", "0").bit_count(1'000'000'000) == 1,
                "smallest positive rate");
    const auto max = std::numeric_limits<std::size_t>::max();
    test::check(FixtureConfig::parse("1.000", "0").bit_count(max) == max, "full capacity");
    test::check(FixtureConfig::parse("0.5", "42").bit_count(max) == max / 2, "large product");
    test::check(FixtureConfig::parse("0", "42").bit_count(1) == 0, "clean control");

    for (auto rate : {"", "-1", "1.01", "2", "0.", "0.1x", "0.0000000001", "NaN",
                      "0,25", "0.1e0", "inf", "01", " 0.1"}) {
        test::expect_error<std::invalid_argument>(rate, [rate] { FixtureConfig::parse(rate, "0"); });
    }
    for (auto seed : {"", "42.0", "4294967296", "-1", "+0", "1a", "00"}) {
        test::expect_error<std::invalid_argument>(seed, [seed] { FixtureConfig::parse("1", seed); });
    }
    test::expect_error<std::invalid_argument>("positive rate too small", [] {
        FixtureConfig::parse("0.01", "42").bit_count(6);
    });
    test::expect_error<std::invalid_argument>("rate above capacity", [] {
        FixtureConfig{FixtureConfig::scale + 1, 0}.bit_count(6);
    });
    test::expect_error<std::invalid_argument>("empty input", [] { FixtureConfig{0, 0}.bit_count(0); });
}

} // namespace

int main() try {
    check_rates();
    stegano::compute::CpuSerialBackend backend;
    const Image::Pixels original{10, 35, 0, 32, 255, 13};
    const Image cover(3, 2, original);
    const auto trial = FixtureService::generate(cover, FixtureConfig::parse("0.5", "42"), backend);
    const auto& m = trial.manifest;
    // Independently derived selected indices [0,1,4], expected bits [1,0,0].
    test::check(trial.image.pixels() == Image::Pixels{11, 34, 0, 32, 254, 13}, "subset vector");
    test::check(m.bit_count == 3 && m.cover_id == 0x048c64710080ece6ULL &&
                m.fixture_id == 0xfda058207e480b4dULL &&
                m.experiment_id() == 0x2637aeaf7265bf9eULL, "manifest identity");
    const auto repeat = FixtureService::generate(cover, FixtureConfig::parse("0.5000", "42"), backend);
    test::check(trial.image.pixels() == repeat.image.pixels() &&
                m.experiment_id() == repeat.manifest.experiment_id(), "repeat trial");
    const auto other = FixtureService::generate(cover, FixtureConfig::parse("0.5", "43"), backend);
    test::check(other.image.pixels() == Image::Pixels{10, 35, 1, 32, 255, 13}, "different seed");
    const auto full = FixtureService::generate(cover, FixtureConfig::parse("1", "42"), backend);
    test::check(full.image.pixels() == Image::Pixels{11, 35, 1, 32, 255, 12} &&
                full.manifest.bit_count == 6, "full capacity vector");
    test::check(cover.pixels() == original, "cover mutated");

    // Exercise several engine state transitions, odd extents and the largest seed.
    Image::Pixels pixels(41 * 25);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<std::uint8_t>((31 * i + 17) % 256);
    }
    const Image odd(41, 25, std::move(pixels));
    const auto pattern = FixtureService::generate(
        odd, FixtureConfig::parse("0.137", "4294967295"), backend);
    test::check(pattern.manifest.bit_count == 140 &&
                pattern.manifest.fixture_id == 0x040937ceb72353daULL, "large vector");
    const auto measured = FixtureService::verify(odd, pattern.image, pattern.manifest, backend);
    test::check(measured.status == FidelityStatus::ok && measured.ber == 0 &&
                measured.effective_rate_bpp == 140.0 / 1025 &&
                measured.counts.max_abs_difference == 1 && measured.counts.changed_pixels == 80,
                "odd fixture recovery");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
