#pragma once

#include "stegano/compute/compute_backend.hpp"
#include "stegano/execution/performance.hpp"
#include "stegano/statistics/result_comparator.hpp"

#include <chrono>
#include <optional>
#include <utility>

namespace stegano::application {

// Run a single resident workload. Services define the computation and its
// interpretation once, so both clocks include exactly the same host work.
class BenchmarkRunner {
    using Backend = compute::IComputeBackend;
    using Clock = std::chrono::steady_clock;

    static const auto& raw(const domain::AnalysisResult& r) { return r.raw; }
    static const auto& raw(const domain::GeneratedFixture& r) { return r.image; }
    static const auto& raw(const domain::FidelityResult& r) { return r.counts; }

    // Time only a completed host result. Input preparation, comparisons and
    // file output must stay outside the measured interval for both backends.
    template<class Compute>
    static auto timed(Backend& worker, Compute& compute, execution::WallTimes& times, bool record) {
        const auto start = Clock::now();
        auto result = compute(worker);
        const auto elapsed = Clock::now() - start;
        if (record) {
            times.samples.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
        }
        return result;
    }

    template<class Compute>
    static auto iteration(Backend& target, Backend* reference, Compute& compute,
                          execution::Performance& samples, unsigned index) {
        const bool record = index >= samples.warmup;
        if (!reference) return timed(target, compute, samples.cpu, record);

        // Alternate CPU-first and CUDA-first to distribute cache effects.
        // Compare every pair, including warmups, retaining only this pair.
        std::optional<decltype(compute(target))> expected;
        if (index % 2 == 0) expected = timed(*reference, compute, samples.cpu, record);
        auto actual = timed(target, compute, samples.cuda, record);
        if (!expected) expected = timed(*reference, compute, samples.cpu, record);
        statistics::require_agreement(raw(*expected), raw(actual));
        if (record && samples.capture_device_times) {
            samples.device_times.push_back(target.device_run()->timings);
        }
        return actual;
    }

public:
    template<class Compute, class Finish>
    static auto run(Backend& backend, execution::Performance* report, Compute calculate, Finish finish) {
        auto reference = backend.device_run() ? compute::make_backend("cpu") : nullptr;
        if (!report) {
            // Ordinary one-shot path, including profiler runs.
            auto result = calculate(backend);
            if (reference) statistics::require_agreement(calculate(*reference), result);
            return finish(backend, std::move(result));
        }

        // Clear previous results now, publish new samples only after every
        // comparison succeeds. A failed warmup invalidates the run too.
        report->cpu = {};
        report->cuda = {};
        report->speedup.reset();
        report->device_times.clear();
        report->validate();
        auto samples = *report;
        samples.cpu.samples.reserve(samples.repetitions);
        if (reference) samples.cuda.samples.reserve(samples.repetitions);

        auto compute = [&](Backend& worker) { return finish(worker, calculate(worker)); };
        const auto last = samples.warmup + samples.repetitions - 1;
        for (unsigned i = 0; i < last; ++i) {
            iteration(backend, reference.get(), compute, samples, i);
        }
        auto result = iteration(backend, reference.get(), compute, samples, last);
        samples.summarize();
        *report = std::move(samples);
        return result;
    }
};

} // namespace stegano::application
