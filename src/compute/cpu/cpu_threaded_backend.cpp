#include "stegano/compute/compute_backend.hpp"
#include "../trial_map.hpp"
#include "operations.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace stegano::compute {

namespace {

using namespace domain;
using Clock = std::chrono::steady_clock;

// Keep frequently updated counters of different workers on separate cache lines.
template<class T>
struct alignas(64) Local {
    T counts{};
};

void merge(RsTally& dst, const RsTally& src) {
    dst.regular += src.regular;
    dst.singular += src.singular;
    dst.unchanged += src.unchanged;
}

void merge(RawAnalysis& dst, const RawAnalysis& src) {
    for (std::size_t i = 0; i < dst.histogram.size(); ++i) dst.histogram[i] += src.histogram[i];
    dst.rs.groups += src.rs.groups;
    merge(dst.rs.observed_positive, src.rs.observed_positive);
    merge(dst.rs.observed_negative, src.rs.observed_negative);
    merge(dst.rs.inverted_positive, src.rs.inverted_positive);
    merge(dst.rs.inverted_negative, src.rs.inverted_negative);
}

void merge(RawFidelity& dst, const RawFidelity& src) {
    dst.bit_errors += src.bit_errors;
    dst.unexpected_pixels += src.unexpected_pixels;
    dst.changed_pixels += src.changed_pixels;
    dst.squared_error_sum += src.squared_error_sum;
    dst.max_abs_difference = std::max(dst.max_abs_difference, src.max_abs_difference);
}

// Decisions come from the canonical serial RNG stream, independent of which
// worker claims a pixel. An unselected pixel has the sentinel value 2.
std::uint8_t expected(std::uint8_t original, std::uint8_t decision) {
    return decision == 2 ? original : static_cast<std::uint8_t>((original & 0xfeU) | decision);
}

class CpuThreadedBackend final : public IComputeBackend {
    execution::CpuRun run_;

    void begin() {
        run_.stages.clear();
        run_.local_bytes = run_.decision_bytes = 0;
        run_.wall_ms = 0;
    }

    void finish(Clock::time_point start) {
        run_.wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    void stage(std::string_view name, std::string_view unit, std::size_t count,
               const execution::CpuTask& task) {
        run_.stages.push_back(execution::run_cpu_stage(run_.config, count, name, unit, task));
    }

public:
    explicit CpuThreadedBackend(execution::CpuConfig config) {
        config.validate();
        run_.config = config;
    }

    std::string_view name() const noexcept override { return "cpu-threaded"; }
    const execution::CpuRun* cpu_run() const noexcept override { return &run_; }

    RawAnalysis analyze_raw(const Image& image) override {
        const auto start = Clock::now();
        begin();
        const auto& pixels = image.pixels();
        const auto width = image.width();
        cpu::validate_image(image);

        // Thread w writes only to local[w]. Even a constant image where every increment targets
        // the same bin needs no atomic histogram updates. The scheduler assigns half-open ranges
        // [first,end).
        std::vector<Local<RawAnalysis>> local(run_.config.threads);
        run_.local_bytes = local.size() * sizeof(local.front());
        stage("histogram", "pixels", pixels.size(), [&](unsigned w, std::size_t first, std::size_t end) {
            auto& histogram = local[w].counts.histogram;
            for (auto i = first; i < end; ++i) ++histogram[pixels[i]];
        });

        // RS tasks count complete horizontal groups, never individual pixels.
        // Row tails remain in the histogram but cannot start an RS group.
        constexpr auto stride = RsCounts::group_width;
        const auto columns = width / stride;
        stage("rs", "groups", columns * image.height(), [&](unsigned w, std::size_t first, std::size_t end) {
            auto& rs = local[w].counts.rs;
            rs.groups += end - first;
            // first indexes groups. The quotient and remainder locate a row and column in a
            // domain of width floor(width/4). Process only the contiguous groups left in that
            // row, then recompute the address from the actual pixel width. A chunk may span
            // several rows.
            while (first < end) {
                const auto col = first % columns;
                const auto n = std::min(columns - col, end - first);
                const auto* row = pixels.data() + (first / columns) * width + col * stride;
                for (std::size_t i = 0; i < n; ++i) cpu::observe_group(row + stride * i, rs);
                first += n;
            }
        });
        // Both stages have joined their threads. Merge private counts without locks. The integer
        // sum is independent of task assignment and completion order.
        RawAnalysis result;
        for (const auto& worker : local) merge(result, worker.counts);
        finish(start);
        return result;
    }

    Image generate_fixture(const Image& cover, FixtureConfig config) override {
        const auto start = Clock::now();
        begin();
        const auto decisions = trial_map(cover, config);
        run_.decision_bytes = decisions.size();
        auto pixels = cover.pixels();
        stage("fixture", "pixels", pixels.size(), [&](unsigned, std::size_t first, std::size_t end) {
            for (auto i = first; i < end; ++i) pixels[i] = expected(pixels[i], decisions[i]);
        });
        finish(start);
        return Image(cover.width(), cover.height(), std::move(pixels));
    }

    RawFidelity verify_fixture(const Image& cover, const Image& test, FixtureConfig config) override {
        const auto start = Clock::now();
        begin();
        const auto& original = cover.pixels();
        const auto& observed = test.pixels();
        cpu::validate_pair(cover, test);
        const auto decisions = trial_map(cover, config);
        std::vector<Local<RawFidelity>> local(run_.config.threads);
        run_.local_bytes = local.size() * sizeof(local.front());
        run_.decision_bytes = decisions.size();
        stage("fidelity", "pixels", original.size(), [&](unsigned w, std::size_t first, std::size_t end) {
            auto& raw = local[w].counts;
            for (auto i = first; i < end; ++i) {
                const auto sample = expected(original[i], decisions[i]);
                cpu::record_sample(raw, original[i], observed[i], sample, decisions[i] != 2);
            }
        });
        RawFidelity result;
        for (const auto& worker : local) merge(result, worker.counts);
        finish(start);
        return result;
    }
};

} // namespace

std::unique_ptr<IComputeBackend> make_threaded_backend(execution::CpuConfig config) {
    return std::make_unique<CpuThreadedBackend>(config);
}

} // namespace stegano::compute
