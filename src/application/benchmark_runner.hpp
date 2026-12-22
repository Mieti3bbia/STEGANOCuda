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
    static auto iteration(Backend& target, Backend* reference, Backend* one, Compute& compute,
                          execution::Performance& samples, unsigned index) {
        const bool record = index >= samples.warmup;
        if (!reference) return timed(target, compute, samples.cpu, record);

        // Alternate order. A one-worker baseline changes only p, keeping
        // scheduling, chunk size and all thread lifecycle costs identical.
        std::optional<decltype(compute(target))> expected;
        std::optional<decltype(compute(target))> baseline;
        if (index % 2 == 0) expected = timed(*reference, compute, samples.cpu, record);
        if (one && index % 2 == 0) baseline = timed(*one, compute, samples.one_worker, record);
        auto& wall = samples.cpu_threads ? samples.threaded : samples.cuda;
        auto actual = timed(target, compute, wall, record);
        if (one && !baseline) baseline = timed(*one, compute, samples.one_worker, record);
        if (!expected) expected = timed(*reference, compute, samples.cpu, record);
        statistics::require_agreement(raw(*expected), raw(actual));
        if (baseline) statistics::require_agreement(raw(*expected), raw(*baseline));
        if (record && samples.capture_device_times) {
            if (const auto* cpu = target.cpu_run()) {
                auto& stages = samples.cpu_stages.emplace_back();
                for (const auto& stage : cpu->stages) stages.push_back({stage.wall_ms, stage.workers});
            } else {
                samples.device_times.push_back(target.device_run()->timings);
            }
        }
        return actual;
    }

public:
    template<class Compute, class Finish>
    static auto run(Backend& backend, execution::Performance* report, Compute calculate, Finish finish) {
        const auto* cpu = backend.cpu_run();
        auto reference = backend.device_run() || cpu ? compute::make_backend("cpu") : nullptr;
        if (!report) {
            // The Colab image form takes this path. Call the requested backend once and check
            // parallel counts against the serial loop. Then finish interprets one result. Skip
            // warmup, repeated sampling and timing summaries.
            auto result = calculate(backend);
            if (reference) statistics::require_agreement(calculate(*reference), result);
            return finish(backend, std::move(result));
        }

        // Clear previous results now, publish new samples only after every
        // comparison succeeds. A failed warmup invalidates the run too.
        execution::Performance samples;
        samples.warmup = report->warmup;
        samples.repetitions = report->repetitions;
        samples.capture_device_times = report->capture_device_times;
        *report = samples;
        report->validate();
        std::unique_ptr<Backend> one;
        // Distinguish the comparison with the serial CPU from strong scaling. To measure T(1),
        // keep the policy and chunk size of T(p) and change only the thread count.
        if (cpu) {
            samples.cpu_threads = cpu->config.threads;
            if (samples.cpu_threads > 1) {
                execution::ExecutionConfig config;
                config.backend = "cpu-threaded";
                config.cpu = cpu->config;
                config.cpu.threads = 1;
                one = compute::make_backend(config);
            }
        }
        samples.cpu.samples.reserve(samples.repetitions);
        if (cpu) samples.threaded.samples.reserve(samples.repetitions);
        else if (reference) samples.cuda.samples.reserve(samples.repetitions);

        auto compute = [&](Backend& worker) { return finish(worker, calculate(worker)); };
        const auto last = samples.warmup + samples.repetitions - 1;
        for (unsigned i = 0; i < last; ++i) {
            iteration(backend, reference.get(), one.get(), compute, samples, i);
        }
        auto result = iteration(backend, reference.get(), one.get(), compute, samples, last);
        if (samples.cpu_threads == 1) samples.one_worker = samples.threaded;
        samples.summarize();
        *report = std::move(samples);
        return result;
    }
};

} // namespace stegano::application
