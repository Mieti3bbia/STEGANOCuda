#include "check.hpp"
#include "stegano/application/batch_executor.hpp"
#include "stegano/compute/compute_backend.hpp"
#include "stegano/io/report_writer.hpp"
#include "stegano/statistics/result_comparator.hpp"

#include <cuda_runtime_api.h>
#include <filesystem>
#include <iostream>

using namespace stegano;
using namespace stegano::execution;
using namespace stegano::application;
using test::check;

namespace {

BatchResult run(const std::vector<ImageJob>& jobs, const Options& flags,
                const std::vector<DeviceIdentity>& devices) {
    auto plan = plan_batch(flags, jobs.size(), devices);
    auto result = BatchExecutor::run(plan, jobs);
    for (const auto& job : result.jobs) check(job.status == "ok", job.error);
    check(result.ok() && result.peak_in_flight <= plan.batch_size, "batch status or capacity");
    for (std::size_t w = 0; w < plan.workers.size(); ++w) {
        const auto& worker = result.workers[w];
        check(worker.completed == plan.workers[w].jobs, "wrong assignment");
        if (!plan.workers[w].device) continue;
        std::vector<std::size_t> ids;
        for (const auto& group : worker.transfers) {
            check(group.run.ordinal == plan.workers[w].config.device &&
                  group.run.uuid == plan.workers[w].device->uuid, "wrong worker device");
            ids.insert(ids.end(), group.ids.begin(), group.ids.end());
        }
        check(ids == worker.completed, "missing or duplicated transfer");
    }
    return result;
}

void compare(const BatchResult& expected, const BatchResult& actual) {
    check(expected.jobs.size() == actual.jobs.size(), "incomplete result");
    for (std::size_t i = 0; i < expected.jobs.size(); ++i) {
        const auto& a = expected.jobs[i];
        const auto& b = actual.jobs[i];
        check(a.raster == b.raster && a.analysis && b.analysis, "raster or analysis missing");
        statistics::require_agreement(a.analysis->raw, b.analysis->raw);
        auto normalized = *b.analysis;
        normalized.backend = a.analysis->backend;
        check(io::ReportWriter::render(*a.analysis, "image", io::ReportFormat::json) ==
              io::ReportWriter::render(normalized, "image", io::ReportFormat::json), "interpreted report");
    }
}

} // namespace

int main(int argc, char** argv) try {
    check(argc == 2 || argc == 3, "expected fixtures and optional multi");
    int count{};
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && !count)) {
        std::cout << "SKIPPED: no accessible CUDA device\n";
        return 77;
    }
    check(status == cudaSuccess, cudaGetErrorString(status));
    const auto visible = compute::visible_devices();
    const bool multi = argc == 3;
    if (multi && visible.size() < 2) {
        std::cout << "SKIPPED: two distinct physical GPUs required\n";
        return 77;
    }
    const auto dir = std::filesystem::path(argv[1]);
    std::vector<ImageJob> jobs{{(dir / "tiny.pgm").u8string(),{}}, {(dir / "analysis.pgm").u8string(),{}}};
    const auto more = ImageJob::synthetic({"uniform",37,11,42,{}}, 5);
    jobs.insert(jobs.end(), more.begin(), more.end());
    const auto reference = run(jobs, {}, {});
    const auto single = run(jobs, {{"--backend","cuda-optimized"},{"--gpu-count","1"}}, visible);
    compare(reference, single);
    if (!multi) {
        compare(reference, run(jobs, {{"--backend","cuda-naive"},{"--device","0"}}, visible));
        for (const auto* host : {"pageable","pinned"}) {
            const auto packed = run(jobs, {{"--backend","cuda-optimized"},{"--host-memory",host},
                {"--transfer-strategy","batched"},{"--aggregation-strategy","partial"},
                {"--buffer-reuse","on"},{"--batch-size","3"}}, visible);
            compare(reference, packed);
            const auto& groups = packed.workers.front().transfers;
            check(groups.size() == 3 && groups[0].ids.size() == 3 && groups[2].ids.size() == 1 &&
                  groups[2].run.reused_slots == 1, "uneven packed transfers and workspace reuse");
        }
        if (count == 1) {
            test::expect_error<std::invalid_argument>("unavailable second device", [&] {
                plan_batch({{"--backend","cuda-optimized"},{"--gpu-count","2"}}, jobs.size(), visible);
            });
        }
        std::cout << "Single GPU batch agreed with CPU, including mixed shapes and packed transfers\n";
        return 0;
    }

    // Find an independent physical pair. A second logical partition of the
    // same device does not qualify as a second board for this comparison.
    std::size_t second = 1;
    while (second < visible.size() && (!visible[second].available ||
           visible[second].uuid == visible[0].uuid || visible[second].pci_bus_id == visible[0].pci_bus_id)) {
        ++second;
    }
    if (second == visible.size()) {
        std::cout << "SKIPPED: no independent second physical GPU\n";
        return 77;
    }
    const auto id = std::to_string(second);
    std::cout << "physical_gpu_ordinals=0," << id << '\n';
    for (const auto* schedule : {"contiguous", "round-robin"}) {
        Options flags{{"--backend","cuda-optimized"},{"--devices","0," + id},{"--schedule",schedule},
                      {"--gpu-count","2"},{"--batch-size","4"},{"--device-0-transfer-strategy","batched"},
                      {"--device-" + id + "-host-memory","pinned"},{"--device-" + id + "-streams","2"},
                      {"--device-" + id + "-transfer-strategy","async"},{"--device-" + id + "-block-dim","33"}};
        if (std::string(schedule) == "contiguous") flags["--images-per-device"] = "2,5";
        const auto result = run(jobs, flags, visible);
        compare(reference, result);
        compare(single, result);
        check(!result.workers[0].completed.empty() && !result.workers[1].completed.empty(), "idle physical GPU");
        std::cout << schedule << " GPUs " << visible[0].uuid << " and " << visible[second].uuid
                  << ", batch wall ms " << result.wall_ms << '\n';
    }
    const auto idle = run({jobs.front()}, {{"--backend","cuda-naive"},{"--devices","0," + id}}, visible);
    check(idle.workers[1].completed.empty(), "more devices than images");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
