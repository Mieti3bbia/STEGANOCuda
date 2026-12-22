#include "check.hpp"
#include "stegano/application/analysis_service.hpp"
#include "stegano/compute/cpu_serial_backend.hpp"
#include "stegano/io/report_writer.hpp"

#include <iostream>
#include <limits>

using namespace stegano;
using namespace stegano::domain;
using test::check;
using test::expect_error;

namespace {

// Host-only stand-in exercises the comparison path, never GPU performance.
class TestBackend final : public compute::IComputeBackend {
    compute::CpuSerialBackend cpu;
    execution::DeviceRun run;
public:
    unsigned calls{}, mismatch{};
    std::string_view name() const noexcept override { return "test"; }
    const execution::DeviceRun* device_run() const noexcept override { return &run; }
    RawAnalysis analyze_raw(const Image& image) override {
        auto result = cpu.analyze_raw(image);
        if (++calls == mismatch) {
            --result.histogram[0];
            ++result.histogram[1];
        }
        return result;
    }
    Image generate_fixture(const Image&, FixtureConfig) override { throw std::logic_error("unexpected"); }
    RawFidelity verify_fixture(const Image&, const Image&, FixtureConfig) override {
        throw std::logic_error("unexpected");
    }
};

void comparisons() {
    const Image image(8, 8, Image::Pixels(64, 0));
    TestBackend backend;
    execution::Performance p;
    p.warmup = 2;
    p.repetitions = 11;
    p.capture_device_times = true;
    const auto run = [&] { application::AnalysisService::analyze(image, backend, &p); };
    run();
    check(backend.calls == 13 && p.cuda.samples.size() == 11 && p.cpu.samples.size() == 11,
          "warmup excluded from both series");
    check(p.device_times.size() == 11, "capture one device timing per measured pair");
    for (unsigned fail : {1U, 7U, 13U}) {
        backend.calls = 0;
        backend.mismatch = fail;
        expect_error<std::runtime_error>("failed agreement must abort", run);
        check(p.device_times.empty(), "discard device timings after failed comparison");
        check(backend.calls == fail && !p.speedup && p.cpu.samples.empty() && p.cuda.samples.empty(),
              "no stale samples or ratio after failed comparison");
    }
    backend.calls = 0;
    backend.mismatch = 1;
    expect_error<std::runtime_error>("single-call diagnostics must also compare", [&] {
        application::AnalysisService::analyze(image, backend);
    });
    check(backend.calls == 1, "single call did not start a benchmark");
}

// Exercise the device fields of the writer on CPU. The values describe
// a test plan only. No timing or physical GPU evidence is inferred.
void execution_record() {
    using namespace execution;
    const Options flags{{"--backend", "cuda-optimized"}, {"--geometry", "2d"},
                        {"--aggregation-strategy", "partial"}, {"--block-dim", "8,4"}};
    const auto config = parse_config(flags, Operation::analyze);
    DeviceRun device;
    device.model = "test \"device\"\n";
    device.limits = {{1024, 1024, 64}, {65535, 65535, 1}, 1024, 2048, 32, 49152, 1};
    const Image image(3, 1, {0, 1, 2});
    for (auto k : {Kernel::histogram, Kernel::merge, Kernel::rs}) {
        const auto width = k == Kernel::merge ? 256U : image.width();
        device.launches.push_back(resolve(config, k, width, 1, device.limits, {1024, 16, 0, 49152},
                                          [](unsigned) { return 1U; }));
    }
    const auto json = io::ReportWriter::render(
        {"analyze", config.backend, flags, &device, image, {}, "ok"});
    check(json.find(R"("model":"test \"device\"\u000a")") != std::string::npos, "escape device text");
    check(json.find(R"("block_dim":[8,4,1],"grid_dim":[1,1,1])") != std::string::npos &&
          json.find(R"("aggregation":"partial")") != std::string::npos &&
          json.find(R"("kernel":"merge","status":"completed")") != std::string::npos,
          "record optimized launch and merge");
    check(json.find(R"("kernel":"rs","status":"no_work")") != std::string::npos &&
          json.find(R"("grid_dim":null)") != std::string::npos &&
          json.find(R"("thread_efficiency":null,"load_balance_efficiency":null)") != std::string::npos &&
          json.find(R"("theoretical_occupancy":null)") != std::string::npos, "empty RS launch");

    // Reuse the synthetic device plan to exercise the notebook response even
    // on CPU-only hosts. The input has no complete group, so RS must be skipped.
    compute::CpuSerialBackend serial;
    auto result = application::AnalysisService::analyze(image, serial);
    result.backend = config.backend;
    const auto single = io::ReportWriter::single_analysis(result, "image.pgm", &device, nullptr);
    check(single.find(R"("device":"test \"device\"\u000a")") != std::string::npos &&
          single.find(R"("block_dim":[8,4,1],"grid_dim":[1,1,1])") != std::string::npos &&
          single.find(R"("threads_per_block":32,"blocks":1)") != std::string::npos &&
          single.find(R"("aggregation":"partial")") != std::string::npos &&
          single.find(R"("kernel":"merge","status":"completed")") != std::string::npos &&
          single.find(R"("kernel":"rs","status":"no_work")") != std::string::npos,
          "interactive response includes effective CUDA geometry and skipped kernels");
    for (const auto* field : {"\"uuid\"", "\"performance\"", "\"thread_efficiency\"", "\"samples\""})
        check(single.find(field) == std::string::npos, "interactive response should omit profiling data");
}

void statistics_and_reports() {
    execution::Performance p;
    p.cpu.samples = {1, 3, 5, 7, 9, 2, 4, 6, 8, 1000};
    p.cuda.samples.assign(10, 2.75);
    p.summarize();
    check(p.cpu.median == 5.5 && p.cpu.iqr == 4.5 && p.cuda.iqr == 0 && p.speedup == 2,
          "ratio of medians and interpolated IQR");
    check(p.cpu.samples[1] == 3, "preserve sample order");
    p.cuda.samples.assign(10, 11);
    p.summarize();
    check(p.speedup == 0.5, "preserve slowdowns");

    execution::DeviceRun device;
    device.visible_devices = 4; // Visibility alone is never evidence of scaling.
    const execution::Options flags;
    const Image image(3, 1, {0, 1, 2});
    const io::ExecutionReport report{"analyze", "test", flags, &device, image, {}, "ok", &p};
    const auto json = io::ReportWriter::render(report);
    check(json.find("\"speedup\":0.5") != std::string::npos &&
          json.find("\"gpu_count\":1") != std::string::npos &&
          json.find("\"parallel_efficiency\":null") != std::string::npos, "correct single GPU scope");
    check(io::ReportWriter::performance_text(p, &device).find("0.5x") != std::string::npos,
          "readable speedup");

    execution::Launch launch;
    launch.mapping = {3, 1, 2, 1};
    launch.tuning.schedule = execution::TileSchedule::dynamic;
    launch.tuning.tiles_per_claim = 2;
    launch.blocks = 2;
    launch.work_items = 3;
    launch.threads = 64;
    launch.kernel = execution::Kernel::histogram;
    device.launches.push_back(launch);
    check(io::ReportWriter::performance_text(p, &device).find("schedule=dynamic") != std::string::npos,
          "scheduled launches have no analytic thread efficiency");
    device.tile_traces.push_back(execution::verify_tiles(launch, {0, 0}, {2, 1}, 3));
    const auto text = io::ReportWriter::performance_text(p, &device);
    check(text.find("idle blocks=1") != std::string::npos && text.find("block load balance=50%") != std::string::npos,
          "text reports the measured block distribution");
    const auto traced = io::ReportWriter::render(report);
    check(traced.find(R"("owners":[0,0])") != std::string::npos &&
          traced.find(R"("queue_atomics":3)") != std::string::npos, "completed assignment trace");

    p.cuda.samples.assign(10, 0);
    p.summarize();
    check(!p.speedup && io::ReportWriter::render(report).find("timer_resolution") != std::string::npos,
          "zero median cannot produce a speedup");
    p.cuda.samples[0] = std::numeric_limits<double>::infinity();
    expect_error<std::runtime_error>("nonfinite timing", [&] { p.summarize(); });
    p.cuda.samples.pop_back();
    expect_error<std::logic_error>("missing repetition", [&] { p.summarize(); });
}

} // namespace

int main() try {
    statistics_and_reports();
    execution_record();
    comparisons();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
