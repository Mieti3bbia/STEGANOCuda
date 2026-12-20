#include "stegano/io/report_writer.hpp"
#include "stegano/io/fixture_files.hpp"
#include "report_format.hpp"

#include <algorithm>

namespace stegano::io {
namespace {

using detail::JsonObject;
using application::BatchResult;
using application::ImageJob;
using execution::BatchPlan;

void settings(JsonObject& out, const execution::Options& flags) {
    for (const auto& entry : flags) out.field(entry.first, entry.second);
}

void worker_json(JsonObject& out, const execution::WorkerPlan& plan, const application::WorkerResult& worker) {
    if (plan.device) {
        out.field("device", plan.config.device);
        out.field("uuid", plan.device->uuid);
        out.field("pci_bus_id", plan.device->pci_bus_id);
    } else out.null("device");
    out.object("settings", [&](JsonObject& opts) { settings(opts, plan.settings); });
    if (plan.config.backend == "cpu-threaded") {
        out.numbers("claimed_ids", worker.claimed);
        out.field("pixels", worker.pixels);
        out.field("capacity_wait_ms", worker.capacity_wait_ms);
    }
    if (plan.config.backend == "cpu-threaded" && plan.config.cpu.dynamic) out.null("planned_ids");
    else out.numbers("planned_ids", plan.jobs);
    out.numbers("completed_ids", worker.completed);
    out.field("wall_ms", worker.wall_ms);
    if (worker.error.empty()) out.null("error");
    else out.field("error", worker.error);
    out.field("batched", plan.batched);
    // Transfer timings belong to the entire group and appear only once.
    out.objects("transfers", worker.transfers.size(), [&](JsonObject& group, std::size_t i) {
        const auto& transfer = worker.transfers[i];
        group.numbers("image_ids", transfer.ids);
        group.object("effective", [&](JsonObject& effective) {
            detail::effective_json(effective, plan.config.backend, &transfer.run, "batch");
        });
    });
}

void job_json(JsonObject& out, std::size_t id, const ImageJob& input, const application::JobResult& job,
              const execution::WorkerPlan& worker, application::BatchComparison comparison) {
    out.field("id", id);
    out.field("source", input.source);
    out.field("worker", job.worker);
    if (worker.device) out.field("device", worker.config.device);
    else out.null("device");
    if (input.matrix) {
        out.field("generator", "matrix.v1");
        out.field("seed", input.matrix->seed);
    }
    out.field("status", job.status);
    if (job.raster) out.field("raster_id", FixtureFiles::hex_id(*job.raster));
    else out.null("raster_id");
    if (job.analysis) {
        out.null("error");
        const bool threaded = worker.config.backend == "cpu-threaded";
        const bool paired = comparison == application::BatchComparison::paired;
        const bool pending = comparison == application::BatchComparison::pending;
        out.field("comparison", !worker.device && !(threaded && (paired || pending)) ? "reference" :
                                pending ? "pending" : "passed");
        out.object("analysis", [&](JsonObject& record) {
            detail::analysis_json(record, *job.analysis, input.source);
        });
    } else {
        out.field("error", job.error);
        out.field("comparison", "unverified");
        out.null("analysis");
    }
}

} // namespace

std::string ReportWriter::batch(const BatchPlan& plan, const std::vector<ImageJob>& jobs,
                                const BatchResult& result, const execution::Options& requested,
                                ReportFormat format) {
    const auto& first = plan.workers.front();
    const auto gpu_count = first.device ? plan.workers.size() : 0;
    const auto status = result.ok() ? "ok" : result.succeeded ? "partial" : "failed";
    if (format == ReportFormat::text) {
        auto out = detail::report_stream();
        out << "Batch " << status << "  " << first.config.backend << "  " << plan.schedule
            << "  images=" << result.succeeded << '/' << jobs.size() << "  GPUs=" << gpu_count
            << "  wall_ms=" << result.wall_ms << '\n';
        if (plan.threaded()) {
            out << "CPU workers=" << plan.workers.size() << "  images/chunk="
                << first.config.cpu.chunk_size << "  peak raster bytes=" << result.peak_raster_bytes << '\n';
        }
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const auto& job = result.jobs[i];
            out << "Job " << i << "  worker=" << job.worker << "  " << job.status << "  ";
            if (job.analysis) out << render(*job.analysis, std::filesystem::u8path(jobs[i].source), format);
            else out << jobs[i].source << "  " << job.error << '\n';
        }
        for (std::size_t i = 0; i < result.workers.size(); ++i) {
            if (!result.workers[i].error.empty()) out << "Worker " << i << "  " << result.workers[i].error << '\n';
        }
        return out.str();
    }
    return detail::json_report([&](JsonObject& out) {
        out.field("schema", "steganocuda.batch.v1");
        out.field("status", status);
        out.field("backend", first.config.backend == "cpu" ? "cpu-serial" : first.config.backend);
        if (plan.threaded()) {
            detail::cpu_policy(out, first.config.cpu);
            out.field("peak_raster_bytes", result.peak_raster_bytes);
            out.object("cpu_stage", [&](JsonObject& stage) { detail::cpu_stage(stage, *result.cpu_stage); });
        } else out.field("schedule", plan.schedule);
        out.field("image_count", jobs.size());
        out.field("succeeded", result.succeeded);
        out.field("failed", jobs.size() - result.succeeded);
        out.field("batch_size", plan.batch_size);
        out.field("peak_reserved_images", result.peak_in_flight);
        out.field("gpu_count", gpu_count);
        const auto participating = std::count_if(result.workers.begin(), result.workers.end(),
            [](const auto& worker) { return !worker.completed.empty(); });
        out.field("participating_gpu_count", gpu_count ? participating : 0);
        out.object("requested", [&](JsonObject& flags) { settings(flags, requested); });
        double slowest = 0, total = 0;
        for (const auto& worker : result.workers) {
            slowest = std::max(slowest, worker.wall_ms);
            total += worker.wall_ms;
        }
        out.field("timing_scope", !plan.threaded() && result.comparison == application::BatchComparison::in_worker ?
            "dispatch_through_join_including_io_and_validation" : "dispatch_through_join_including_io");
        out.field("wall_ms", result.wall_ms);
        out.field("slowest_worker_ms", slowest);
        if (result.ok() && total > 0) {
            out.field("worker_time_imbalance", slowest / (total / static_cast<double>(result.workers.size())) - 1);
        } else out.null("worker_time_imbalance");
        out.objects("workers", result.workers.size(), [&](JsonObject& worker, std::size_t i) {
            worker_json(worker, plan.workers[i], result.workers[i]);
        });
        out.objects("jobs", result.jobs.size(), [&](JsonObject& job, std::size_t i) {
            job_json(job, i, jobs[i], result.jobs[i], plan.workers[result.jobs[i].worker],
                     result.comparison);
        });
    });
}

} // namespace stegano::io
