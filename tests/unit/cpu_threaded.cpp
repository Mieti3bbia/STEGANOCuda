#include "check.hpp"
#include "stegano/application/analysis_service.hpp"
#include "stegano/application/batch_benchmark.hpp"
#include "stegano/compute/cpu_serial_backend.hpp"
#include "stegano/statistics/result_comparator.hpp"

#include <algorithm>
#include <atomic>
#include <iostream>
#include <numeric>

using namespace stegano;
using namespace stegano::execution;
using namespace stegano::application;
using test::check;
using test::expect_error;

namespace {

void coverage() {
    for (bool dynamic : {false, true}) {
        for (auto chunk : std::vector<std::size_t>{1, 7, 500, SIZE_MAX}) {
            const CpuConfig cfg{5, chunk, dynamic};
            for (std::size_t n : {0U, 1U, 4U, 17U, 103U}) {
                std::vector<std::atomic<unsigned>> visits(n);
                for (auto& v : visits) v = 0;
                std::vector<unsigned> owners(cfg.chunks(n));
                const auto stage = run_cpu_stage(cfg, n, "test", "items",
                    [&](unsigned w, std::size_t first, std::size_t end) {
                        check(first < end && end <= n && first % chunk == 0, "valid task interval");
                        for (auto i = first; i < end; ++i) check(++visits[i] == 1, "overlap");
                        owners[first / chunk] = w;
                    });
                check(stage.owners == owners, "record the actual chunk owner");
                check(std::all_of(visits.begin(), visits.end(), [](const auto& v) { return v == 1; }),
                      "exact coverage");
                if (!n) check(stage.workers.empty(), "empty domain launches no threads");
            }
        }
        expect_error<std::runtime_error>("join before exception propagation", [&] {
            run_cpu_stage({3, 5, dynamic}, 70, "throw", "items", [](unsigned, auto begin, auto) {
                if (!begin) throw std::runtime_error("intentional");
            });
        });
    }
    const CpuConfig c{3, 2, false};
    check(c.range(13, 0).second == 6 && c.range(13, 1).first == 6 &&
          c.range(13, 2).first == 10 && c.range(13, 2).second == 13, "chunk aligned static boundaries");
    check(c.range(SIZE_MAX, 2).second == SIZE_MAX, "clipped boundary cannot overflow");
    for (const auto& key : {"--cpu-threads", "--chunk-size"}) {
        for (const auto* bad : {"-1", "0", "1.5", "18446744073709551616"}) {
            expect_error<std::invalid_argument>("invalid count", [&] {
                parse_config({{"--backend", "cpu-threaded"}, {key, bad}}, Operation::analyze);
            });
        }
    }
}

void backends() {
    compute::CpuSerialBackend oracle;
    for (const auto* policy : {"static", "dynamic"}) {
        for (const auto* workers : {"1", "4"}) {
            const auto cfg = parse_config({{"--backend", "cpu-threaded"}, {"--cpu-threads", workers},
                                            {"--schedule", policy}, {"--chunk-size", "7"}}, Operation::analyze);
            auto threaded = compute::make_backend(cfg);
            check(!threaded->device_run() && threaded->cpu_run(), "CPU backend identity");
            for (unsigned width : {1U, 3U, 4U, 5U, 37U, 257U}) {
                const auto image = domain::synthetic_matrix({"uniform", width, 11, 42, {}});
                statistics::require_agreement(oracle.analyze_raw(image), threaded->analyze_raw(image));
                const auto& rs = threaded->cpu_run()->stages.at(1);
                check(rs.items == (width / 4) * 11 && rs.unit == "groups", "row tails");
                for (const auto* rate : {"0", "0.5", "1"}) {
                    const auto trial = domain::FixtureConfig::parse(rate, "72");
                    const auto expected = oracle.generate_fixture(image, trial);
                    const auto observed = threaded->generate_fixture(image, trial);
                    statistics::require_agreement(expected, observed);
                    for (const auto* test : {&image, &observed}) {
                        statistics::require_agreement(oracle.verify_fixture(image, *test, trial),
                                                      threaded->verify_fixture(image, *test, trial));
                    }
                }
            }
        }
    }
}

void mixed_batches() {
    const auto jobs = std::vector<ImageJob>{
        {"narrow", domain::MatrixConfig{"uniform", 3, 21, 1, {}}},
        {"wide", domain::MatrixConfig{"uniform", 1025, 65, 2, {}}},
        {"uneven", domain::MatrixConfig{"uniform", 75, 4, 3, {}}},
        {"tail", domain::MatrixConfig{"uniform", 4, 1, 4, {}}},
        {"last", domain::MatrixConfig{"uniform", 5, 31, 5, {}}}};
    const auto reference = BatchExecutor::run(plan_batch({}, jobs.size(), {}), jobs);
    for (const auto* schedule : {"static", "dynamic"}) {
        const auto plan = plan_batch({{"--backend", "cpu-threaded"}, {"--cpu-threads", "4"},
                                      {"--chunk-size", "2"}, {"--batch-size", "1"}, {"--schedule", schedule}},
                                     jobs.size(), {});
        check(plan.workers.size() == 4 && !has_scaling_baseline(plan), "no GPU claim");
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto result = BatchExecutor::run(plan, jobs);
            check(result.ok() && result.peak_in_flight == 1 && result.peak_raster_bytes == 1025 * 65,
                  "one live image at a time");
            std::vector<std::size_t> owners;
            for (std::size_t w = 0; w < result.workers.size(); ++w) {
                const auto& worker = result.workers[w];
                check(worker.claimed == worker.completed && worker.capacity_wait_ms <= worker.wall_ms, "worker load");
                for (auto id : worker.claimed) {
                    owners.push_back(id);
                    check(result.jobs[id].worker == w && result.jobs[id].raster == reference.jobs[id].raster,
                          "stable IDs and actual owner");
                    statistics::require_agreement(reference.jobs[id].analysis->raw, result.jobs[id].analysis->raw);
                }
            }
            std::sort(owners.begin(), owners.end());
            check(owners == std::vector<std::size_t>{0,1,2,3,4}, "tail included once");
        }
        auto invalid = jobs;
        invalid[1].matrix->width = 0;
        const auto partial = BatchExecutor::run(plan, invalid);
        check(!partial.ok() && partial.succeeded == jobs.size() - 1 &&
              partial.jobs[1].status == "input_error" && partial.jobs.back().status == "ok", "isolate failures");
    }
}

void scaling() {
    Performance p;
    p.cpu_threads = 4;
    p.cpu.samples.assign(10, 5.0);
    p.threaded.samples.assign(10, 2.0);
    p.one_worker.samples.assign(10, 6.0);
    p.summarize();
    check(p.speedup == 2.5 && p.strong_scaling_speedup == 3 && p.parallel_efficiency == 0.75,
          "distinguish serial speedup and worker scaling");
    p.one_worker.samples.assign(10, 0.0);
    p.summarize();
    check(!p.parallel_efficiency && !p.strong_scaling_speedup && p.speedup == 2.5, "invalid baseline");
}

} // namespace

int main() try {
    coverage();
    backends();
    mixed_batches();
    scaling();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
