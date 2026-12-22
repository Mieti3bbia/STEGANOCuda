#include "stegano/io/report_writer.hpp"
#include "stegano/io/fixture_files.hpp"
#include "report_format.hpp"

#include <array>
#include <algorithm>

namespace stegano::io {
namespace {

using detail::JsonObject;
using namespace execution;

auto axes(Shape s) { return std::array{s.x, s.y, s.z}; }

void device_json(JsonObject& out, const DeviceRun& d) {
    out.field("ordinal", d.ordinal);
    out.field("visible_devices", d.visible_devices);
    out.field("model", d.model);
    out.field("uuid", d.uuid);
    out.field("compute_capability", std::to_string(d.major) + "." + std::to_string(d.minor));
    out.field("sm_count", d.sm_count);
    out.field("warp_size", d.limits.warp_size);
    out.field("driver_api_version", d.driver);
    out.field("runtime_version", d.runtime);
    out.field("toolkit_version", d.toolkit);
    out.numbers("max_block_dim", axes(d.limits.block));
    out.numbers("max_grid_dim", axes(d.limits.grid));
    out.field("max_threads_per_block", d.limits.threads_per_block);
    out.field("max_threads_per_sm", d.limits.threads_per_sm);
    out.field("copy_engines", d.limits.copy_engines);
    out.field("shared_bytes_per_block", d.limits.shared_bytes);
    out.field("optin_shared_bytes_per_block", d.limits.optin_shared_bytes);
    out.field("total_bytes", d.total_memory);
    out.field("free_bytes_before_allocation", d.free_memory);
    out.field("allocation_bytes", d.allocation_bytes);
}

void tuning_json(JsonObject& out, const Launch& p) {
    const auto& t = p.tuning;
    out.field("instances", p.instances);
    out.field("traversal", t.tile_width ? "tiled" : "stride");
    if (t.schedule != TileSchedule::legacy) {
        out.field("tile_schedule", name(t.schedule));
        out.field("tile_count", p.mapping.tiles());
        out.field("trace_assignments", t.trace_assignments);
        if (t.schedule == TileSchedule::dynamic) out.field("tiles_per_claim", t.tiles_per_claim);
        else out.null("tiles_per_claim");
    }
    if (t.tile_width) {
        out.field("tile_width", t.tile_width);
        out.field("tile_height", t.tile_height);
        out.field("tile_area", std::uint64_t{t.tile_width} * t.tile_height);
    } else {
        out.field("elements_per_thread", t.elements);
    }
    out.field("aggregation", name(t.aggregation));
    out.field("reduction", name(t.reduction));
    out.field("required_shared_bytes", p.required_bytes);
    out.field("partial_bytes", p.partial_bytes);
    if (p.kernel == Kernel::histogram) {
        out.field("memory_strategy", t.shared_histogram() ? "shared" : "global");
        if (t.shared_histogram()) {
            out.field("partial_histograms", t.replicas);
            out.field("padding", t.padding);
        }
    }
    if (t.uses_subgroups()) out.field("subgroup_size", t.subgroup);
}

// Interactive analysis also needs the effective shape. Each kernel covers its own domain
// (pixels, RS groups or bins to merge) and can use a different grid. Rows shorter than four
// pixels give an empty RS grid.
void launch_shape(JsonObject& out, const Launch& p, bool preview) {
    out.field("kernel", name(p.kernel));
    out.field("status", p.work_items ? (preview ? "planned" : "completed") : "no_work");
    out.field("geometry", p.spatial ? "2d" : "1d");
    out.field("grid_mode", name(p.mode));
    out.field("automatic_block", p.automatic_block);
    out.field("block_reduced_for_limits", p.reduced_block);
    out.field("limited_grid", p.limited_grid);
    out.field("columns", p.columns);
    out.field("rows", p.rows);
    out.field("work_items", p.work_items);
    out.numbers("block_dim", axes(p.block));
    if (p.work_items) out.numbers("grid_dim", axes(p.grid));
    else out.null("grid_dim");

    out.field("threads_per_block", p.threads_per_block);
    out.field("blocks", p.blocks);
    out.field("launched_threads", p.threads);
}

void launch_json(JsonObject& out, const Launch& p, bool optimized, bool preview) {
    launch_shape(out, p, preview);
    // Only the experimental report estimates the work distribution.
    const auto work = work_distribution(p);
    if (p.tuning.schedule == TileSchedule::legacy) {
        out.field("threads_with_work", work.threads_with_work);
        out.field("max_items_per_thread", work.max_items_per_thread);
    } else {
        // The rectangular grid-stride formula does not model a queue.
        out.null("threads_with_work");
        out.null("max_items_per_thread");
    }
    out.field("thread_efficiency", work.thread_efficiency);
    out.field("load_balance_efficiency", work.load_balance_efficiency);
    out.field("warps_per_block", p.warps_per_block);
    out.field("launched_warps", p.warps);

    // Empty RS domains still have kernel limits, but no launch or occupancy.
    const auto if_launched = [&](const char* key, auto value) {
        if (p.work_items) out.field(key, value);
        else out.null(key);
    };
    if_launched("logical_lane_utilization", p.lane_fill);
    out.field("kernel_max_threads", p.limits.threads_per_block);
    out.field("registers_per_thread", p.limits.registers_per_thread);
    out.field("static_shared_bytes", p.limits.static_shared_bytes);
    out.field("max_dynamic_shared_bytes", p.limits.max_dynamic_bytes);
    out.field("dynamic_shared_bytes", p.dynamic_bytes);
    out.field("max_resident_warps_per_sm", p.max_warps_per_sm);
    if_launched("theoretical_active_blocks_per_sm", p.active_blocks_per_sm);
    if_launched("theoretical_active_warps_per_sm", p.active_warps_per_sm);
    if_launched("theoretical_occupancy", p.theoretical_occupancy);
    if (optimized) tuning_json(out, p);
    out.null("achieved_occupancy");
    out.field("achieved_occupancy_status", p.work_items ? "not_profiled" : "no_work");
}

void times_json(JsonObject& out, const char* key, const WallTimes& times) {
    if (times.samples.empty()) {
        out.null(key);
        return;
    }
    out.object(key, [&](JsonObject& series) {
        series.field("median", times.median);
        series.field("iqr", times.iqr);
        series.numbers("samples", times.samples);
    });
}

void performance_json(JsonObject& out, const Performance& p) {
    const bool gpu = !p.cuda.samples.empty();
    out.field("scope", "compute_wall");
    out.field("warmup", p.warmup);
    out.field("repetitions", p.repetitions);
    out.field("gpu_count", gpu ? 1 : 0);
    times_json(out, "cpu_ms", p.cpu);
    times_json(out, "cuda_ms", p.cuda);
    out.field("speedup", p.speedup);
    out.field("speedup_status", !gpu && !p.cpu_threads ? "reference" : p.speedup ? "ok" : "timer_resolution");
    if (p.cpu_threads) {
        out.field("cpu_threads", p.cpu_threads);
        times_json(out, "threaded_ms", p.threaded);
        times_json(out, "one_worker_ms", p.one_worker);
        out.field("strong_scaling_speedup", p.strong_scaling_speedup);
        out.field("parallel_efficiency", p.parallel_efficiency);
        out.field("parallel_efficiency_status", p.parallel_efficiency ? "ok" : "timer_resolution");
        return;
    }
    // Strong scaling needs a one-GPU baseline and p distinct GPUs.
    out.null("parallel_efficiency");
    out.field("parallel_efficiency_status", gpu ? "single_gpu" : "cpu_reference");
}

void workload_json(JsonObject& out, const ExecutionReport& r) {
    out.field("width", r.input.width());
    out.field("height", r.input.height());
    out.field("pixels", r.input.pixels().size());
    out.field("raster_id", FixtureFiles::hex_id(domain::raster_id(r.input)));
    if (r.experiment_id) out.field("experiment_id", FixtureFiles::hex_id(*r.experiment_id));
    if (r.requested.count("--synthetic")) {
        out.field("generator", "matrix.v1");
        if (r.requested.at("--synthetic") == "constant" && !r.requested.count("--intensity")) {
            out.field("default_intensity", 0);
        }
    }
}

void device_policy(JsonObject& out, const DeviceRun& d, bool optimized, std::string_view command) {
    const auto& m = d.memory;
    if (optimized) {
        out.field("policy", "optimized.v1");
        out.field("aggregation", "per-kernel");
        out.field("chunks", d.chunks);
        if (m.chunk_rows) out.field("chunk_rows_limit", m.chunk_rows);
        else out.null("chunk_rows_limit");
        if (command != "preview") {
            out.field("reused_slots", d.reused_slots);
            out.field("reserved_device_bytes", d.reserved_bytes);
        }
        out.field("pinned_staging_bytes", d.staging_bytes);
        out.field("overlap_requested", m.overlap);
        out.null("overlap_observed");
    } else {
        out.field("policy", "naive.v1");
        const bool fixture = command == "generate" || (command == "preview" && !d.launches.empty() &&
                                                        d.launches.front().kernel == Kernel::fixture);
        out.field("aggregation", fixture ? "none" : "global-atomics");
    }
    out.field("transfer", m.asynchronous ? "asynchronous" : "synchronous");
    out.field("host_memory", m.pinned ? "pinned" : "pageable");
    out.field("streams", m.streams);
    out.field("buffer_reuse", m.reuse);

    if (command == "preview") {
        out.null("timing_ms");
        return;
    }
    // These are diagnostics for the final invocation only. The paired
    // wall-time samples for speedup live in the separate performance object.
    out.object("timing_ms", [&](JsonObject& times) {
        times.field("compute_path_wall", d.timings.compute_path_ms);
        times.field("allocation_wall", d.timings.allocation_ms);
        times.field("h2d_event_sum", d.timings.upload_ms);
        times.field("kernel_event_sum", d.timings.kernels_ms);
        if (d.timings.histogram_ms) {
            times.field("histogram_event", d.timings.histogram_ms);
            times.field("rs_event", d.timings.rs_ms);
        }
        times.field("d2h_event_sum", d.timings.download_ms);
    });
}

} // namespace

void detail::cpu_policy(JsonObject& out, const CpuConfig& config) {
    out.field("cpu_threads", config.threads);
    out.field("schedule", config.schedule());
    out.field("chunk_size", config.chunk_size);
}

void detail::cpu_workers(JsonObject& out, const std::vector<CpuWorker>& workers) {
    out.objects("workers", workers.size(), [&](JsonObject& entry, std::size_t w) {
        const auto& worker = workers[w];
        entry.field("worker", w);
        entry.field("chunks", worker.chunks);
        entry.field("work_items", worker.items);
        entry.field("wall_ms", worker.wall_ms);
        entry.field("finish_gap_ms", worker.finish_gap_ms);
    });
}

void detail::cpu_stage(JsonObject& out, const CpuStage& stage) {
    out.field("stage", stage.name);
    out.field("unit", stage.unit);
    out.field("status", stage.items ? "completed" : "no_work");
    out.field("work_items", stage.items);
    out.field("chunks", stage.chunks);
    out.numbers("chunk_owners", stage.owners);
    out.field("trace_truncated", stage.chunks > stage.owners.size());
    out.field("wall_ms", stage.wall_ms);
    std::size_t active = 0, busiest = 0;
    for (const auto& worker : stage.workers) {
        if (worker.items) ++active;
        busiest = std::max(busiest, worker.items);
    }
    out.field("workers_with_work", active);
    if (busiest) {
        const auto mean = static_cast<double>(stage.items) / static_cast<double>(stage.workers.size());
        out.field("load_balance_efficiency", mean / static_cast<double>(busiest));
    } else out.null("load_balance_efficiency");
    cpu_workers(out, stage.workers);
}

void detail::effective_json(JsonObject& out, std::string_view backend, const execution::DeviceRun* run,
                            std::string_view command, const CpuRun* cpu) {
    out.field("backend", backend);
    const bool optimized = backend == "cuda-optimized";
    if (run) {
        out.object("device", [&](JsonObject& device) { device_json(device, *run); });
        device_policy(out, *run, optimized, command);
        if (!run->launches.empty() && run->launches.front().tuning.schedule != TileSchedule::legacy) {
            out.field("cuda_naive_check", run->tile_reference_checked ? "passed" : "unverified");
            out.objects("assignment_traces", run->tile_traces.size(), [&](JsonObject& t, std::size_t i) {
                const auto& p = run->launches.at(i);
                const auto& trace = run->tile_traces[i];
                t.field("kernel", name(p.kernel));
                t.field("scope", "separate_diagnostic");
                t.field("unit", p.kernel == Kernel::histogram ? "pixels" : "groups");
                t.numbers("owners", trace.owners);
                t.numbers("tiles_per_block", trace.tiles);
                t.numbers("items_per_block", trace.items);
                t.numbers("attempts_per_block", trace.attempts);
                t.field("idle_blocks", trace.idle);
                t.field("successful_claims", trace.successful);
                t.field("exhausted_claims", trace.exhausted);
                t.field("queue_atomics", trace.successful + trace.exhausted);
                t.field("shared_bin_atomics", p.kernel == Kernel::histogram ? p.work_items : 0);
                t.field("load_balance_efficiency", trace.balance);
                t.field("imbalance", trace.imbalance);
                t.field("coefficient_of_variation", trace.cv);
                t.numbers("control_ms", trace.control_ms);
            });
        }
    } else {
        out.null("device");
    }
    if (cpu) {
        cpu_policy(out, cpu->config);
        out.field("cpu_wall_ms", cpu->wall_ms);
        out.field("peak_work_bytes", cpu->local_bytes + cpu->decision_bytes);
        out.field("local_counter_bytes", cpu->local_bytes);
        out.field("decision_map_bytes", cpu->decision_bytes);
        out.objects("stages", cpu->stages.size(), [&](JsonObject& stage, std::size_t i) {
            cpu_stage(stage, cpu->stages[i]);
        });
    }
    out.objects("kernels", run ? run->launches.size() : 0, [&](JsonObject& kernel, std::size_t i) {
        launch_json(kernel, run->launches[i], optimized, command == "preview");
    });
}

std::string ReportWriter::single_analysis(const domain::AnalysisResult& result, std::string_view source,
                                         const execution::DeviceRun* device, const execution::CpuRun* cpu) {
    // Reuse the representation of counts and inconclusive results. The notebook receives one
    // response on stdout without creating an execution file or exposing the device UUID.
    return detail::json_report([&](JsonObject& out) {
        out.field("schema", "steganocuda.single.v1");
        out.object("analysis", [&](JsonObject& data) { detail::analysis_json(data, result, source); });
        out.object("effective", [&](JsonObject& plan) {
            plan.field("backend", result.backend);
            if (cpu) detail::cpu_policy(plan, cpu->config);
            if (device) {
                plan.field("device", device->model);
                plan.field("ordinal", device->ordinal);
            }
            plan.objects("kernels", device ? device->launches.size() : 0, [&](JsonObject& kernel, std::size_t i) {
                const auto& launch = device->launches[i];
                launch_shape(kernel, launch, false);
                if (result.backend == "cuda-optimized") tuning_json(kernel, launch);
            });
        });
    });
}

std::string ReportWriter::render(const ExecutionReport& r) {
    return detail::json_report([&](JsonObject& out) {
        out.field("schema", "steganocuda.execution.v1");
        out.field("command", r.command);
        out.field("status", r.outcome);
        out.object("requested", [&](JsonObject& requested) {
            for (const auto& option : r.requested) requested.field(option.first, option.second);
        });
        out.object("workload", [&](JsonObject& workload) { workload_json(workload, r); });
        out.object("comparison", [&](JsonObject& comparison) {
            comparison.field("reference", "cpu-serial");
            comparison.field("status", r.device || r.cpu_run ? "passed" : "reference");
        });
        out.object("effective", [&](JsonObject& effective) {
            detail::effective_json(effective, r.backend, r.device, r.command, r.cpu_run);
        });
        if (r.performance) {
            out.object("performance", [&](JsonObject& perf) { performance_json(perf, *r.performance); });
        } else {
            out.null("performance");
        }
    });
}

std::string ReportWriter::performance_text(const execution::Performance& p, const execution::DeviceRun* device) {
    auto out = detail::report_stream();
    out << "Compute wall time (ms)  warmup=" << p.warmup << "  repetitions=" << p.repetitions
        << "\nCPU median=" << p.cpu.median.value() << "  IQR=" << p.cpu.iqr.value();
    if (p.cpu_threads) {
        out << "\nCPU threaded (" << p.cpu_threads << " workers) median=" << p.threaded.median.value()
            << "  IQR=" << p.threaded.iqr.value() << "\nSpeedup (serial / threaded)=";
        if (p.speedup) out << *p.speedup << "x";
        else out << "unavailable";
        out << "\nOne-worker median=" << p.one_worker.median.value();
        if (p.strong_scaling_speedup)
            out << "  S(p)=" << *p.strong_scaling_speedup << "x  E(p)=" << 100.0 * *p.parallel_efficiency << '%';
        else out << "  Scaling unavailable (timer resolution)";
        out << '\n';
        return out.str();
    }
    if (!device) {
        out << "\nSpeedup and parallel efficiency unavailable (serial reference only)\n";
        return out.str();
    }
    out << "\nCUDA median=" << p.cuda.median.value() << "  IQR=" << p.cuda.iqr.value()
        << "\nSpeedup (CPU / CUDA)=";
    if (p.speedup) out << *p.speedup << "x";
    else out << "unavailable (timer resolution)";
    out << "\nParallel efficiency unavailable (one GPU)\n";
    for (std::size_t i = 0; i < device->launches.size(); ++i) {
        const auto& k = device->launches[i];
        if (k.tuning.schedule != execution::TileSchedule::legacy) {
            out << execution::name(k.kernel) << " schedule=" << execution::name(k.tuning.schedule)
                << "  tiles=" << k.mapping.tiles() << "  blocks=" << k.blocks;
            if (k.tuning.schedule == execution::TileSchedule::dynamic)
                out << "  tiles/claim=" << k.tuning.tiles_per_claim;
            if (!k.work_items) out << "  no work";
            else if (i < device->tile_traces.size()) {
                const auto& trace = device->tile_traces[i];
                out << "  separate diagnostic: idle blocks=" << trace.idle;
                if (trace.balance) out << "  block load balance=" << 100.0 * *trace.balance << '%';
            }
            out << '\n';
            continue;
        }
        out << execution::name(k.kernel) << " thread efficiency=";
        if (k.threads) {
            const auto work = execution::work_distribution(k);
            out << 100.0 * *work.thread_efficiency
                << "% (" << work.threads_with_work << "/" << k.threads << " assigned work)"
                << "  load balance efficiency=" << 100.0 * *work.load_balance_efficiency
                << "%  max items/thread=" << work.max_items_per_thread << '\n';
        } else {
            out << "unavailable (no work)\n";
        }
    }
    return out.str();
}

} // namespace stegano::io
