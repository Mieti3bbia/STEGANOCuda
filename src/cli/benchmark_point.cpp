#include "benchmark.hpp"
#include "options.hpp"

#include "stegano/application/analysis_service.hpp"
#include "stegano/application/batch_benchmark.hpp"
#include "stegano/application/fixture_service.hpp"
#include "stegano/io/fixture_files.hpp"
#include "stegano/io/pgm_codec.hpp"
#include "../io/report_format.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <set>
#include <utility>

namespace stegano::cli {
namespace {

using Clock = std::chrono::steady_clock;
using io::detail::JsonObject;
using io::detail::json_report;
using execution::checked_product;
using execution::checked_sum;
using execution::Operation;
using Size = std::pair<std::size_t, std::size_t>;
using Backend = compute::IComputeBackend;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Budget the workload before any large raster or CUDA workspace is created.
// This is a conservative bound on algorithm data, not process RSS.
struct Budget {
    std::uint64_t limit, host{}, device{};
    void check() const {
        if (checked_sum(host, device, "peak bytes") > limit)
            throw std::length_error("workload exceeds --max-bytes " + std::to_string(limit));
    }
    void reserve(std::uint64_t bytes, bool gpu = false) {
        auto& value = gpu ? device : host;
        value = checked_sum(value, bytes, "peak bytes");
        check();
    }
};

domain::Image read(const std::string& path, const Budget& budget) {
    const auto file = std::filesystem::u8path(path);
    if (std::filesystem::file_size(file) > budget.limit)
        throw std::length_error("PGM file exceeds --max-bytes");
    return io::PgmCodec::read(file);
}

struct Input {
    Size shape;
    std::string raster;
};

Input describe(const application::ImageJob& job, const Budget& budget) {
    if (job.matrix) {
        domain::validate_matrix(*job.matrix);
        return {{job.matrix->width, job.matrix->height}, {}};
    }
    const auto image = read(job.source, budget);
    return {{image.width(), image.height()}, io::FixtureFiles::hex_id(domain::raster_id(image))};
}

void describe_input(JsonObject& out, const Input& input, const application::ImageJob& job) {
    out.field("width", input.shape.first);
    out.field("height", input.shape.second);
    if (job.matrix) {
        out.field("generator", "matrix.v1");
        out.field("distribution", job.matrix->distribution);
        out.field("seed", job.matrix->seed);
        if (job.matrix->distribution == "constant") out.field("intensity", unsigned(job.matrix->intensity.value_or(0)));
    } else {
        out.field("source", job.source);
        out.field("raster_id", input.raster);
    }
}

// One preview per distinct shape on each selected physical device. No kernels
// run here. A packed group can share partials, so summing the largest slab
// per image is conservative even for the one-GPU scaling baseline.
void preview(JsonObject& out, Backend& backend, Operation op, const std::set<Size>& sizes,
             Budget& budget, std::uint64_t group) {
    out.field("backend", backend.name());
    if (!backend.device_run()) return;
    std::uint64_t device{}, staging{};
    std::vector<Size> shapes(sizes.begin(), sizes.end());
    out.field("uuid", backend.device_run()->uuid);
    out.objects("shapes", shapes.size(), [&](JsonObject& entry, std::size_t i) {
        const auto [width, height] = shapes[i];
        backend.preview(op, width, height);
        const auto* run = backend.device_run();
        // The extra diagnostic pass stores an owner per tile and block
        // statistics. Include the host copies and their JSON representation.
        for (const auto& p : run->launches) {
            if (!p.tuning.trace_assignments) continue;
            budget.reserve(checked_product(p.mapping.tiles(), 48, "tile traces"));
            budget.reserve(checked_product(p.blocks, 256, "tile block records"));
        }
        entry.field("width", width);
        entry.field("height", height);
        entry.object("effective", [&](JsonObject& effective) {
            io::detail::effective_json(effective, backend.name(), run, "preview");
        });
        device = std::max(device, run->allocation_bytes);
        staging = std::max(staging, run->staging_bytes);
    });
    budget.reserve(checked_product(device, group, "packed device memory"), true);
    budget.reserve(checked_product(staging, group, "pinned staging"));
}

void intervals(JsonObject& out, const execution::Timings& t) {
    out.field("allocation_ms", t.allocation_ms);
    out.field("h2d_ms", t.upload_ms);
    out.field("kernel_ms", t.kernels_ms);
    if (t.histogram_ms) {
        out.field("histogram_ms", t.histogram_ms);
        out.field("rs_ms", t.rs_ms);
    }
    out.field("d2h_ms", t.download_ms);
    out.field("compute_path_ms", t.compute_path_ms);
}

std::string batch_samples(const application::BatchMeasurement& result, bool gpu) {
    return json_report([&](JsonObject& out) {
        out.objects("samples", result.samples.size(), [&](JsonObject& row, std::size_t i) {
            const auto& s = result.samples[i];
            row.field("cpu_ms", s.cpu_ms);
            row.field("wall_ms", s.pipeline_ms);
            row.field("dispatch_ms", s.dispatch_ms);
            row.field("one_gpu_ms", s.one_gpu_ms);
            if (s.one_worker_ms) {
                row.field("one_worker_ms", s.one_worker_ms);
                row.field("peak_raster_bytes", s.peak_raster_bytes);
            }
            row.objects("workers", s.workers.size(), [&](JsonObject& worker, std::size_t j) {
                worker.field("wall_ms", s.workers[j].wall_ms);
                if (s.one_worker_ms) {
                    worker.field("capacity_wait_ms", s.workers[j].capacity_wait_ms);
                    worker.field("pixels", s.workers[j].pixels);
                    worker.numbers("claimed_ids", s.workers[j].claimed);
                }
                if (gpu) intervals(worker, s.workers[j].intervals);
            });
        });
    });
}

void batch(Options& opts, Budget budget, const execution::Performance& policy, bool measure, Clock::time_point start) {
    const auto& plan = *opts.batch;
    const auto live = std::min(plan.batch_size, plan.image_count);
    const bool gpu = plan.workers.front().device.has_value();
    // Includes paired result arrays, job descriptors, transfer records and
    // serialized reports. Cap the diagnostic data even with many devices.
    budget.reserve(checked_product(plan.image_count, gpu || plan.threaded() ? 65536 : 16384, "batch records"));
    budget.reserve(checked_product(plan.workers.size(), 256ULL * policy.repetitions, "worker samples"));
    if (plan.threaded()) {
        budget.reserve(checked_product(plan.image_count, 32ULL * policy.repetitions, "assignment samples"));
        budget.reserve(checked_product(plan.workers.size(), 16384, "CPU worker records"));
    }
    std::vector<Input> inputs;
    std::uint64_t largest{};
    for (const auto& job : opts.jobs) {
        const auto input = describe(job, budget);
        inputs.push_back(input);
        largest = std::max(largest, checked_product(input.shape.first, input.shape.second, "pixels"));
    }
    // Packed transfers may have a second contiguous host copy.
    const auto copies = std::any_of(plan.workers.begin(), plan.workers.end(),
                                    [](const auto& w) { return w.batched; }) ? 2U : 1U;
    budget.reserve(checked_product(checked_product(live, largest, "live images"), copies, "host staging"));
    const auto scaling = application::has_scaling_baseline(plan);
    const auto prepared = elapsed(start);
    const auto planning = Clock::now();
    const auto description = json_report([&](JsonObject& out) {
        out.field("scope", "pipeline_wall");
        if (plan.threaded()) io::detail::cpu_policy(out, plan.workers.front().config.cpu);
        else out.field("schedule", plan.schedule);
        out.field("batch_size", plan.batch_size);
        out.objects("inputs", inputs.size(), [&](JsonObject& item, std::size_t i) {
            describe_input(item, inputs[i], opts.jobs[i]);
        });
        out.objects("workers", plan.workers.size(), [&](JsonObject& worker, std::size_t w) {
            const auto& desc = plan.workers[w];
            if (plan.threaded() && desc.config.cpu.dynamic) worker.null("ids");
            else worker.numbers("ids", desc.jobs);
            worker.field("batched", desc.batched);
            if (desc.device) worker.field("pci_bus_id", desc.device->pci_bus_id);
            auto backend = compute::make_backend(desc.config);
            std::set<Size> shapes;
            for (auto id : desc.jobs) shapes.insert(inputs.at(id).shape);
            // The first worker may also process the entire one-GPU baseline.
            if (w == 0 && scaling) {
                for (const auto& item : inputs) shapes.insert(item.shape);
            }
            preview(worker, *backend, Operation::analyze, shapes, budget, desc.batched ? live : 1);
        });
        out.field("host_bytes_bound", budget.host);
        out.field("device_bytes_bound", budget.device);
    });
    if (!measure) {
        std::cout << description;
        return;
    }
    const auto setup = elapsed(planning);
    const auto result = application::benchmark_batch(plan, opts.jobs, policy);
    std::cout << "{\"plan\":" << description << ",\"measurement\":" << batch_samples(result, gpu)
              << ",\"result\":" << result.report << ",\"setup_ms\":" << setup
              << ",\"preparation_ms\":" << prepared << "}\n";
}

// Single-image timings reuse the same paired runner as analyze/generate/verify.
// No generated trial or user-specified output is written by a benchmark.
void single(Options& opts, Budget budget, execution::Performance policy, bool measure, Clock::time_point start) {
    const auto op = opts.command == "analyze" ? Operation::analyze :
                    opts.command == "generate" ? Operation::generate : Operation::verify;
    const application::ImageJob job{opts.input, opts.matrix};
    const auto input = describe(job, budget);
    const auto [width, height] = input.shape;
    const auto pixels = checked_product(width, height, "input pixels");
    budget.reserve(checked_product(pixels, op == Operation::analyze ? 1 : 3, "resident rasters"));
    budget.reserve(checked_sum(16384, 128ULL * policy.repetitions, "single records"));
    if (opts.execution->backend == "cpu-threaded") {
        const auto workers = opts.execution->cpu.threads;
        if (op != Operation::analyze) budget.reserve(pixels, false);
        budget.reserve(checked_product(workers, 8192 + 512ULL * policy.repetitions, "worker samples"));
        budget.reserve(checked_product(execution::CpuStage::trace_limit, 32, "chunk ownership"));
    }
    std::optional<domain::Image> cover;
    std::optional<domain::FixtureManifest> manifest;
    if (op == Operation::verify) {
        manifest = io::FixtureFiles::read_manifest(opts.manifest);
        cover = read(opts.cover, budget);
        if (cover->width() != width || cover->height() != height || manifest->width != width ||
            manifest->height != height || manifest->cover_id != domain::raster_id(*cover))
            throw std::invalid_argument("invalid verification cover");
    }
    const auto preparing = elapsed(start);
    const auto planning = Clock::now();
    auto backend = compute::make_backend(*opts.execution);
    const auto description = json_report([&](JsonObject& out) {
        out.field("scope", "compute_wall");
        out.objects("inputs", 1, [&](JsonObject& item, std::size_t) { describe_input(item, input, job); });
        if (op == Operation::generate) {
            out.field("rate", opts.trial.rate_text());
            out.field("seed", opts.trial.seed);
        }
        if (manifest) out.field("experiment_id", io::FixtureFiles::hex_id(manifest->experiment_id()));
        if (const auto* cpu = backend->cpu_run()) io::detail::cpu_policy(out, cpu->config);
        preview(out, *backend, op, {input.shape}, budget, 1);
        out.field("host_bytes_bound", budget.host);
        out.field("device_bytes_bound", budget.device);
    });
    if (!measure) {
        std::cout << description;
        return;
    }
    const auto setup = elapsed(planning);
    const auto loading = Clock::now();
    const auto image = opts.matrix ? domain::synthetic_matrix(*opts.matrix) : read(opts.input, budget);
    const auto raster = io::FixtureFiles::hex_id(domain::raster_id(image));
    if (!input.raster.empty() && input.raster != raster)
        throw std::runtime_error("CPU comparison failed at input identity");
    const auto prepared = preparing + elapsed(loading);
    policy.capture_device_times = true;
    const auto compute = [&](Backend& worker, execution::Performance* samples) {
        if (op == Operation::analyze) {
            const auto result = application::AnalysisService::analyze(image, worker, samples);
            return io::ReportWriter::render(result, opts.input, io::ReportFormat::json);
        }
        if (op == Operation::generate) {
            const auto result = application::FixtureService::generate(image, opts.trial, worker, samples);
            return io::FixtureFiles::manifest_json(result.manifest);
        }
        const auto result = application::FixtureService::verify(*cover, image, *manifest, worker, samples);
        return io::ReportWriter::render(result, io::ReportFormat::json);
    };
    auto cpu = compute::make_backend("cpu");
    const auto reference = compute(*cpu, nullptr);
    const auto result = compute(*backend, &policy);
    const auto measurements = json_report([&](JsonObject& out) {
        out.field("raster_id", raster);
        out.object("effective", [&](JsonObject& effective) {
            io::detail::effective_json(effective, backend->name(), backend->device_run(), opts.command, backend->cpu_run());
        });
        out.objects("samples", policy.repetitions, [&](JsonObject& row, std::size_t i) {
            row.field("cpu_ms", policy.cpu.samples.at(i));
            const auto& wall = policy.cpu_threads ? policy.threaded : backend->device_run() ? policy.cuda : policy.cpu;
            row.field("wall_ms", wall.samples.at(i));
            if (policy.cpu_threads) {
                row.field("one_worker_ms", policy.one_worker.samples.at(i));
                const auto& stages = policy.cpu_stages.at(i);
                row.objects("cpu_stages", stages.size(), [&](JsonObject& stage, std::size_t j) {
                    stage.field("stage", backend->cpu_run()->stages.at(j).name);
                    stage.field("wall_ms", stages[j].wall_ms);
                    io::detail::cpu_workers(stage, stages[j].workers);
                });
            }
            if (backend->device_run()) intervals(row, policy.device_times.at(i));
        });
    });
    std::cout << "{\"plan\":" << description << ",\"measurement\":" << measurements
              << ",\"reference\":" << reference << ",\"result\":" << result
              << ",\"setup_ms\":" << setup << ",\"preparation_ms\":" << prepared << "}\n";
}

} // namespace

// Internal protocol. A planning process never times or launches kernels.
// A measurement process revalidates the same request on the current device.
int benchmark_point(execution::Options request) {
    const auto start = Clock::now();
    const auto required = [&](const char* key) {
        auto value = request.extract(key);
        if (value.empty()) throw std::invalid_argument(std::string("missing ") + key);
        return std::move(value.mapped());
    };
    const auto phase = required("--phase");
    const auto algorithm = required("--algorithm");
    if (phase != "plan" && phase != "measure") throw std::invalid_argument("invalid benchmark phase");
    if (algorithm != "analyze" && algorithm != "generate" && algorithm != "verify" && algorithm != "batch")
        throw std::invalid_argument("unsupported algorithm " + algorithm);
    for (const auto* key : {"--output", "--format", "--execution-output"}) {
        if (request.count(key)) throw std::invalid_argument(std::string("invalid case option ") + key);
    }
    execution::Performance policy;
    policy.repetitions = static_cast<unsigned>(execution::unsigned_value(required("--repetitions"), "--repetitions", 1000));
    policy.warmup = static_cast<unsigned>(execution::unsigned_value(required("--warmup"), "--warmup", 100));
    policy.validate();
    const Budget budget{execution::unsigned_value(required("--max-bytes"), "--max-bytes", SIZE_MAX)};
    const auto limit = std::min<std::uint64_t>(4096, budget.limit / 16384);
    if (const auto list = request.find("--input-list"); list != request.end() &&
        std::filesystem::file_size(list->second) > budget.limit)
        throw std::length_error("input list exceeds --max-bytes");
    auto opts = parse_workload(algorithm, std::move(request), static_cast<std::size_t>(limit));
    std::cout.precision(17);
    if (opts.batch) batch(opts, budget, policy, phase == "measure", start);
    else single(opts, budget, policy, phase == "measure", start);
    return 0;
}

} // namespace stegano::cli
