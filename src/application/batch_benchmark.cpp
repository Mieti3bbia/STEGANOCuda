#include "stegano/application/batch_benchmark.hpp"

#include "stegano/io/report_writer.hpp"
#include "stegano/statistics/result_comparator.hpp"

#include <algorithm>
#include <chrono>
#include <numeric>

namespace stegano::application {
namespace {

using execution::BatchPlan;
using Clock = std::chrono::steady_clock;

struct Observation {
    BatchResult result;
    double ms;
};

Observation observe(const BatchPlan& plan, const std::vector<ImageJob>& jobs) {
    const auto start = Clock::now();
    auto result = BatchExecutor::run(plan, jobs, BatchComparison::pending);
    if (!result.ok()) {
        for (const auto& worker : result.workers) {
            if (!worker.error.empty()) throw std::runtime_error(worker.error);
        }
        for (const auto& job : result.jobs) {
            if (!job.error.empty()) throw std::runtime_error(job.error);
        }
        throw std::runtime_error("incomplete batch");
    }
    // Include serialization for both implementations. This temporary report
    // still marks comparisons pending and is never exported.
    const auto json = io::ReportWriter::batch(plan, jobs, result, {}, io::ReportFormat::json);
    if (json.empty()) throw std::runtime_error("empty batch report");
    const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return {std::move(result), ms};
}

void compare(const Observation& ref, const Observation& candidate) {
    for (std::size_t i = 0; i < ref.result.jobs.size(); ++i) {
        const auto& a = ref.result.jobs[i];
        const auto& b = candidate.result.jobs.at(i);
        if (!a.analysis || !b.analysis || a.raster != b.raster) {
            throw std::runtime_error("CPU comparison failed at batch job " + std::to_string(i));
        }
        statistics::require_agreement(a.analysis->raw, b.analysis->raw);
    }
}

WorkerSample summarize(const WorkerResult& worker) {
    WorkerSample s;
    s.wall_ms = worker.wall_ms;
    s.capacity_wait_ms = worker.capacity_wait_ms;
    s.pixels = worker.pixels;
    s.claimed = worker.claimed;
    for (const auto& transfer : worker.transfers) {
        const auto& t = transfer.run.timings;
        s.intervals.allocation_ms += t.allocation_ms;
        s.intervals.upload_ms += t.upload_ms;
        s.intervals.kernels_ms += t.kernels_ms;
        s.intervals.download_ms += t.download_ms;
        s.intervals.compute_path_ms += t.compute_path_ms;
    }
    return s;
}

} // namespace

bool has_scaling_baseline(const BatchPlan& plan) {
    if (plan.workers.size() < 2) return false;
    const auto& first = plan.workers.front();
    // Changing the number of devices must be the only policy change. A
    // heterogeneous override or an idle worker leaves scaling undefined.
    const auto same_policy = [&](const execution::WorkerPlan& worker) {
        auto a = first.settings, b = worker.settings;
        a.erase("--device");
        b.erase("--device");
        return !worker.jobs.empty() && a == b;
    };
    return first.device && std::all_of(plan.workers.begin(), plan.workers.end(), same_policy);
}

BatchMeasurement benchmark_batch(const BatchPlan& plan, const std::vector<ImageJob>& jobs,
                                 const execution::Performance& policy) {
    policy.validate();
    const bool gpu = plan.workers.front().device.has_value();
    const bool threaded = plan.threaded();
    const bool scaling = threaded ? plan.workers.size() > 1 : has_scaling_baseline(plan);
    BatchPlan one = plan;
    if (threaded) {
        auto flags = plan.workers.front().settings;
        flags["--cpu-threads"] = "1";
        flags["--batch-size"] = std::to_string(plan.batch_size);
        one = execution::plan_batch(std::move(flags), jobs.size(), {});
    } else {
        one.workers.resize(1);
        one.workers[0].jobs.resize(jobs.size());
        std::iota(one.workers[0].jobs.begin(), one.workers[0].jobs.end(), std::size_t{0});
    }
    const auto cpu = execution::plan_batch({{"--batch-size", std::to_string(plan.batch_size)},
                                            {"--schedule", threaded ? "contiguous" : plan.schedule}}, jobs.size(), {});
    BatchMeasurement output;
    std::vector<std::optional<std::uint64_t>> identities(jobs.size());
    for (unsigned i = 0; i < policy.warmup + policy.repetitions; ++i) {
        // Alternate both the CPU/target and the one/many order. Each call
        // starts fresh workers, with reuse only within that batch.
        std::optional<Observation> reference, baseline;
        if ((gpu || threaded) && i % 2 == 0) reference = observe(cpu, jobs);
        if (scaling && i % 2 == 0) baseline = observe(one, jobs);
        auto current = observe(plan, jobs);
        if (scaling && !baseline) baseline = observe(one, jobs);
        if ((gpu || threaded) && !reference) reference = observe(cpu, jobs);
        if (reference) compare(*reference, current);
        if (baseline) compare(*baseline, current);
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            const auto raster = current.result.jobs[j].raster;
            if (!raster || (i && identities[j] != raster)) {
                throw std::runtime_error("CPU comparison failed at batch input " + std::to_string(j));
            }
            identities[j] = raster;
        }
        if (i < policy.warmup) continue;
        BatchSample s;
        s.cpu_ms = reference ? reference->ms : current.ms;
        s.pipeline_ms = current.ms;
        s.dispatch_ms = current.result.wall_ms;
        if (threaded) {
            s.one_worker_ms = baseline ? baseline->ms : current.ms;
            s.peak_raster_bytes = current.result.peak_raster_bytes;
        } else if (baseline) s.one_gpu_ms = baseline->ms;
        for (const auto& w : current.result.workers) s.workers.push_back(summarize(w));
        output.samples.push_back(std::move(s));
        if (output.samples.size() == policy.repetitions) {
            current.result.comparison = BatchComparison::paired;
            output.report = io::ReportWriter::batch(plan, jobs, current.result, {}, io::ReportFormat::json);
        }
    }
    return output;
}

} // namespace stegano::application
