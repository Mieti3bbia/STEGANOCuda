#include "stegano/application/fixture_service.hpp"
#include "stegano/statistics/result_comparator.hpp"
#include "stegano/statistics/statistics_interpreter.hpp"

#include <stdexcept>
#include <utility>

namespace stegano::application {
namespace {

void require_shape(const domain::Image& image, const domain::FixtureManifest& manifest) {
    if (image.width() != manifest.width || image.height() != manifest.height ||
        image.pixels().size() != manifest.width * manifest.height) {
        throw std::invalid_argument("image dimensions do not match the manifest");
    }
}

} // namespace

domain::GeneratedFixture FixtureService::generate(const domain::Image& cover,
                                                  domain::FixtureConfig config,
                                                  compute::IComputeBackend& backend) {
    const auto size = domain::checked_fidelity_size(cover.width(), cover.height());
    domain::FixtureManifest manifest{cover.width(), cover.height(), config,
                                     config.bit_count(size), domain::raster_id(cover), 0};
    require_shape(cover, manifest);
    auto image = backend.generate_fixture(cover, config);
    require_shape(image, manifest);
    if (backend.device_run()) {
        statistics::require_agreement(compute::make_backend("cpu")->generate_fixture(cover, config),
                                      image);
    }
    manifest.fixture_id = domain::raster_id(image);
    return {std::move(image), manifest};
}

domain::FidelityResult FixtureService::verify(const domain::Image& cover, const domain::Image& test,
                                              const domain::FixtureManifest& manifest,
                                              compute::IComputeBackend& backend) {
    manifest.validate();
    require_shape(cover, manifest);
    require_shape(test, manifest);
    if (domain::raster_id(cover) != manifest.cover_id) {
        throw std::invalid_argument("cover pixels do not match the manifest");
    }

    // A changed test raster still has measurable errors. Replay the trial
    // before deciding the outcome, even when the file fingerprint differs.
    const auto raw = backend.verify_fixture(cover, test, manifest.config);
    if (backend.device_run()) {
        const auto reference = compute::make_backend("cpu")->verify_fixture(cover, test, manifest.config);
        statistics::require_agreement(reference, raw);
    }
    return statistics::StatisticsInterpreter::interpret_fidelity(
        manifest, std::string(backend.name()), domain::raster_id(test), raw);
}

} // namespace stegano::application
