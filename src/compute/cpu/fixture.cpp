#include "stegano/compute/cpu_serial_backend.hpp"
#include "../trial_map.hpp"
#include "operations.hpp"

#include <random>
#include <stdexcept>
#include <utility>

namespace stegano::compute {
namespace {

using domain::Image;

struct TestSample {
    std::uint8_t expected;
    bool selected;
};

// The order of engine calls is part of mt19937_64-subset-v1. Avoid
// library-specific distributions so GCC and Clang reproduce the same test.
class TrialSequence {
public:
    TrialSequence(domain::FixtureConfig config, const Image& cover)
        : engine_(config.seed),
          needed_(config.bit_count(domain::checked_fidelity_size(cover.width(), cover.height()))) {
        if (cover.pixels().size() != cover.width() * cover.height()) {
            throw std::invalid_argument("incomplete cover image");
        }
    }

    TestSample next(std::uint8_t original, std::uint64_t remaining) {
        if (needed_ == 0 || (needed_ < remaining && draw(remaining) >= needed_)) {
            return {original, false};
        }
        --needed_;
        const auto test_bit = static_cast<unsigned>(engine_() >> 63);
        return {static_cast<std::uint8_t>((original & 0xfeU) | test_bit), true};
    }

private:
    // Reject the short prefix so each residue has the same number of preimages.
    std::uint64_t draw(std::uint64_t bound) {
        const auto threshold = (std::uint64_t{0} - bound) % bound;
        std::uint64_t value;
        do {
            value = engine_();
        } while (value < threshold);
        return value % bound;
    }

    std::mt19937_64 engine_;
    std::uint64_t needed_;
};

} // namespace

domain::Image::Pixels trial_map(const domain::Image& cover, domain::FixtureConfig config) {
    TrialSequence sequence(config, cover);
    const auto& pixels = cover.pixels();
    domain::Image::Pixels decisions(pixels.size());
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        const auto sample = sequence.next(pixels[i], pixels.size() - i);
        decisions[i] = sample.selected ? (sample.expected & 1U) : 2U;
    }
    return decisions;
}

domain::Image CpuSerialBackend::generate_fixture(const domain::Image& cover,
                                                domain::FixtureConfig config) {
    TrialSequence sequence(config, cover);
    auto pixels = cover.pixels();
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = sequence.next(pixels[i], pixels.size() - i).expected;
    }
    return Image(cover.width(), cover.height(), std::move(pixels));
}

domain::RawFidelity CpuSerialBackend::verify_fixture(const domain::Image& cover,
                                                     const domain::Image& test,
                                                     domain::FixtureConfig config) {
    TrialSequence sequence(config, cover);
    const auto& original = cover.pixels();
    const auto& observed = test.pixels();
    cpu::validate_pair(cover, test);

    domain::RawFidelity raw;
    for (std::size_t i = 0; i < original.size(); ++i) {
        const auto sample = sequence.next(original[i], original.size() - i);
        cpu::record_sample(raw, original[i], observed[i], sample.expected, sample.selected);
    }
    return raw;
}

} // namespace stegano::compute
