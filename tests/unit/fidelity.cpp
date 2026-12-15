#include "check.hpp"
#include "stegano/application/fixture_service.hpp"
#include "stegano/compute/cpu_serial_backend.hpp"
#include "stegano/statistics/statistics_interpreter.hpp"

#include <cmath>
#include <iostream>
#include <limits>

using namespace stegano::domain;
using stegano::application::FixtureService;

int main() try {
    stegano::compute::CpuSerialBackend backend;
    const Image cover(3, 2, {10, 35, 0, 32, 255, 13});
    const auto data = FixtureService::generate(cover, FixtureConfig::parse("0.5", "42"), backend);
    const auto& m = data.manifest;
    const auto verify = [&](const Image& image) {
        return FixtureService::verify(cover, image, m, backend);
    };
    const auto ok = verify(data.image);
    test::check(ok.status == FidelityStatus::ok && ok.ber == 0 &&
                ok.mse == 0.5 && ok.changed_fraction == 0.5 && ok.counts.changed_pixels == 3 &&
                ok.counts.squared_error_sum == 3 && ok.counts.max_abs_difference == 1 &&
                std::abs(ok.psnr_db.value() - 51.141103565318915) < 1e-12, "lossless recovery");

    // One selected bit fails. The other two changes still differ from the cover.
    const auto bad = verify(Image(3, 2, {10, 34, 0, 32, 254, 13}));
    test::check(bad.status == FidelityStatus::recovery_mismatch &&
                bad.ber == 1.0 / 3 && bad.counts.bit_errors == 1 &&
                bad.counts.unexpected_pixels == 1 && bad.mse == 2.0 / 6 &&
                std::abs(bad.psnr_db.value() - 52.90201615587573) < 1e-12, "BER denominator");

    // An unselected pixel and a higher bit in a selected pixel were modified.
    const auto changed = verify(Image(3, 2, {9, 34, 255, 32, 254, 13}));
    test::check(changed.status == FidelityStatus::fixture_mismatch && changed.ber == 0 &&
                changed.counts.unexpected_pixels == 2 && changed.counts.changed_pixels == 4 &&
                changed.counts.max_abs_difference == 255 && changed.counts.squared_error_sum == 65028,
                "correct bits alone cannot validate a fixture");

    const Image white(1, 1, {255});
    const auto identical = FixtureService::generate(white, FixtureConfig::parse("1", "42"), backend);
    const auto same = FixtureService::verify(white, identical.image, identical.manifest, backend);
    test::check(same.status == FidelityStatus::ok && same.mse == 0 &&
                same.ber == 0 && !same.psnr_db, "infinite PSNR with nonempty trial");

    const Image zeros(70000, 1, Image::Pixels(70000, 0));
    const auto clean = FixtureService::generate(zeros, FixtureConfig::parse("0", "0"), backend);
    const auto control = FixtureService::verify(zeros, clean.image, clean.manifest, backend);
    test::check(control.status == FidelityStatus::ok && !control.ber && !control.psnr_db &&
                control.mse == 0 && control.changed_fraction == 0, "empty control");
    const Image opposite(70000, 1, Image::Pixels(70000, 255));
    const auto extreme = FixtureService::verify(zeros, opposite, clean.manifest, backend);
    test::check(extreme.counts.squared_error_sum == 4'551'750'000ULL &&
                extreme.mse == 65025 && extreme.psnr_db == 0 && !extreme.ber &&
                extreme.changed_fraction == 1, "64-bit squared error");

    test::expect_error<std::invalid_argument>("wrong dimensions", [&] {
        verify(Image(2, 3, data.image.pixels()));
    });
    test::expect_error<std::invalid_argument>("different cover", [&] {
        FixtureService::verify(data.image, data.image, m, backend);
    });
    test::expect_error<std::invalid_argument>("invalid count", [&] {
        auto wrong = m;
        ++wrong.bit_count;
        FixtureService::verify(cover, data.image, wrong, backend);
    });
    test::expect_error<std::invalid_argument>("inconsistent raw counts", [&] {
        auto raw = ok.counts;
        raw.bit_errors = 4;
        stegano::statistics::StatisticsInterpreter::interpret_fidelity(m, "bad", m.fixture_id, raw);
    });
    test::expect_error<std::invalid_argument>("inconsistent fixture ID", [&] {
        auto wrong = m;
        ++wrong.fixture_id;
        FixtureService::verify(cover, data.image, wrong, backend);
    });
    if (sizeof(std::size_t) >= 8) {
        test::expect_error<std::overflow_error>("squared error bound", [] {
            checked_fidelity_size(std::numeric_limits<std::size_t>::max(), 1);
        });
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
