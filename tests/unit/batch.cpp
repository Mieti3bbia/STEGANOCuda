#include "check.hpp"
#include "stegano/application/batch_benchmark.hpp"
#include "stegano/application/batch_executor.hpp"
#include "stegano/statistics/result_comparator.hpp"

#include <algorithm>
#include <iostream>

using namespace stegano;
using namespace stegano::execution;
using namespace stegano::application;
using test::check;

namespace {

using IDs = std::vector<std::size_t>;
const std::vector<DeviceIdentity> devices{{"a","01"}, {"b","02"}, {"c","03"}};

BatchPlan planned(Options flags, std::size_t n = 7) {
    flags.emplace("--backend", "cuda-optimized");
    return plan_batch(std::move(flags), n, devices);
}

void selection() {
    const auto plan = planned({{"--gpu-count","3"}});
    check(has_scaling_baseline(plan), "one-GPU reference for equal active worker settings");
    check(!has_scaling_baseline(planned({})), "single GPU has no scaling ratio");
    check(!has_scaling_baseline(planned({{"--devices","0,1"},{"--device-1-block-dim","128"}})),
          "different launch policies preclude scaling");
    check(plan.workers.size() == 3 && plan.workers[2].config.device == 2, "visible order");
    check(plan.workers[0].jobs == IDs{0,1,2} && plan.workers[1].jobs == IDs{3,4} &&
          plan.workers[2].jobs == IDs{5,6}, "even contiguous partition and remainder");
    const auto quotas = planned({{"--devices","2,0,1"},{"--images-per-device","2,0,5"}});
    check(!has_scaling_baseline(quotas), "exclude idle devices from scaling claims");
    check(quotas.workers[0].config.device == 2 && quotas.workers[0].jobs == IDs{0,1} &&
          quotas.workers[1].jobs.empty() && quotas.workers[2].jobs == IDs{2,3,4,5,6}, "ordered quotas");
    const auto rr = planned({{"--devices","1,0"},{"--gpu-count","2"},{"--schedule","round-robin"}});
    check(rr.workers[0].jobs == IDs{0,2,4,6} && rr.workers[1].jobs == IDs{1,3,5}, "cyclic");
    for (const auto* schedule : {"contiguous", "round-robin"}) {
        for (std::size_t n = 1; n <= 80; ++n) {
            const auto p = planned({{"--gpu-count","3"},{"--schedule",schedule}}, n);
            IDs counts(n);
            for (const auto& w : p.workers) {
                for (auto id : w.jobs) ++counts.at(id);
            }
            check(std::all_of(counts.begin(), counts.end(), [](auto c) { return c == 1; }), "exact ownership");
            if (n == 1) check(p.workers[1].jobs.empty() && p.workers[2].jobs.empty(), "idle workers");
        }
    }
}

void controls() {
    const auto p = planned({{"--devices","2,0"},{"--geometry","2d"},{"--block-dim","8,4"},
        {"--rs-threads-per-block","3"},{"--num-blocks","5"},{"--device-2-threads-per-block","16"},
        {"--device-2-rs-block-dim","4,2"},{"--device-2-grid-mode","auto"},
        {"--device-2-host-memory","pinned"},{"--device-2-transfer-strategy","async"},
        {"--device-2-streams","2"},{"--device-0-transfer-strategy","batched"}});
    const auto& a = p.workers[0].config;
    const auto& b = p.workers[1].config;
    const auto rs = static_cast<std::size_t>(Kernel::rs);
    check(a.defaults.block->dimensions.x == 16 && a.overrides[rs].block->dimensions.y == 2 &&
          a.defaults.grid->mode == GridMode::automatic && a.memory.streams == 2, "device precedence");
    check(b.defaults.block->dimensions.y == 4 && b.overrides[rs].block->dimensions.x == 3 &&
          b.defaults.grid->mode == GridMode::manual && p.workers[1].batched, "independent choices");

    for (const Options& bad : std::vector<Options>{
        {{"--devices","2,02"}}, {{"--devices","2,1,"}}, {{"--devices","3"}}, {{"--devices","-1"}},
        {{"--devices","0"},{"--gpu-count","2"}}, {{"--gpu-count","0"}}, {{"--gpu-count","4"}},
        {{"--device","0"},{"--devices","0"}}, {{"--schedule","dynamic"}}, {{"--batch-size","0"}},
        {{"--devices","0,1"},{"--images-per-device","1"}}, {{"--images-per-device","8"}},
        {{"--devices","0,1"},{"--images-per-device","0,6"}}, {{"--images-per-device","-1"}},
        {{"--schedule","round-robin"},{"--images-per-device","7"}}, {{"--device-1-streams","1"}},
        {{"--device-0-backend","cpu"}}, {{"--device-0-block-dim","8"},{"--device-0-warps-per-block","3"}},
        {{"--threads-per-block","4"},{"--block-dim","2"},{"--device-0-block-dim","8"}},
        {{"--device-0-streams","2"}}, {{"--transfer-strategy","batched"},{"--chunk-rows","1"}},
        {{"--backend","cuda-naive"},{"--transfer-strategy","batched"}}}) {
        test::expect_error<std::invalid_argument>(bad.begin()->first, [&] { planned(bad); });
    }
    for (const auto& alias : std::vector<DeviceIdentity>{{"a","02"},{"b","01"},{"b",""},{"000","02"},
                                                        {"b","02",false}}) {
        test::expect_error<std::invalid_argument>("unusable or ambiguous device", [&] {
            plan_batch({{"--backend","cuda-naive"},{"--gpu-count","2"}}, 3, {devices[0],alias});
        });
    }
    test::expect_error<std::invalid_argument>("empty", [] { planned({}, 0); });
}

// Exercise the same worker lifecycle on plain CPU jobs. No device identities,
// timing claims or simulated CUDA results enter these host-only checks.
void workers() {
    const auto jobs = ImageJob::synthetic({"uniform",37,11,42,{}}, 13);
    const auto reference = BatchExecutor::run(plan_batch({}, jobs.size(), {}), jobs);
    check(reference.ok() && jobs.back().matrix->seed == 54, "seed by ID");
    auto plan = planned({{"--gpu-count","3"},{"--schedule","round-robin"},{"--batch-size","2"}}, jobs.size());
    for (auto& worker : plan.workers) {
        worker.device.reset();
        worker.config = {};
        worker.settings.clear();
    }
    for (int repeat = 0; repeat < 3; ++repeat) {
        const auto result = BatchExecutor::run(plan, jobs);
        check(result.ok() && result.peak_in_flight <= 2 && result.peak_in_flight >= 1, "bounded workers");
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const auto& got = result.jobs[i];
            check(got.worker == i % 3 && got.raster == reference.jobs[i].raster, "stable order and input");
            statistics::require_agreement(got.analysis->raw, reference.jobs[i].analysis->raw);
        }
        for (std::size_t i = 0; i < 3; ++i) {
            check(result.workers[i].completed == plan.workers[i].jobs, "actual ownership");
        }
    }
    plan.workers[1].config.backend = "invalid";
    const auto failed = BatchExecutor::run(plan, jobs);
    check(!failed.ok() && !failed.workers[1].error.empty() && failed.succeeded == 9, "worker failure");
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        check(failed.jobs[i].status == (i % 3 == 1 ? "worker_error" : "ok"), "other workers finish");
    }
    plan.workers[1].jobs.pop_back();
    test::expect_error<std::invalid_argument>("missing job", [&] { BatchExecutor::run(plan, jobs); });
    plan.workers[1].jobs.push_back(0);
    test::expect_error<std::invalid_argument>("duplicate job", [&] { BatchExecutor::run(plan, jobs); });
}

} // namespace

int main() try {
    selection();
    controls();
    workers();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
