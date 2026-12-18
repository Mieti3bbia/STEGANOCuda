#include "check.hpp"
#include "stegano/application/analysis_service.hpp"
#include "stegano/application/fixture_service.hpp"
#include "stegano/domain/matrix.hpp"
#include "stegano/io/pgm_codec.hpp"
#include "stegano/statistics/result_comparator.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>

using namespace stegano;
using namespace stegano::execution;
using namespace stegano::domain;
using test::check;
using statistics::require_agreement;

namespace {

auto backend(Options options, Operation op) {
    options["--backend"] = "cuda-optimized";
    return compute::make_backend(parse_config(options, op));
}

void close(std::optional<double> a, std::optional<double> b) {
    check(a.has_value() == b.has_value(), "different nulls");
    if (a) check(std::abs(*a - *b) <= 1e-12 * std::max(1.0, std::abs(*a)), "different estimate");
}

void analyze(const Image& image, const Options& options) {
    auto opt = backend(options, Operation::analyze);
    const auto candidate = application::AnalysisService::analyze(image, *opt);
    const auto base = application::AnalysisService::analyze(image, *compute::make_backend("cuda-naive"));
    check(candidate.backend == "cuda-optimized" && base.backend == "cuda-naive", "wrong backend");
    require_agreement(base.raw, candidate.raw);
    check(base.pairs.support == candidate.pairs.support && base.chi_square.status == candidate.chi_square.status &&
          base.rs.status == candidate.rs.status, "analysis status");
    close(base.pairs.q, candidate.pairs.q);
    close(base.chi_square.statistic, candidate.chi_square.statistic);
    close(base.chi_square.p_value, candidate.chi_square.p_value);
    close(base.rs.rate_bpp, candidate.rs.rate_bpp);

    const auto& run = *opt->device_run();
    std::uint64_t pixels = 0, groups = 0, merges = 0;
    for (const auto& p : run.launches) {
        if (p.kernel == Kernel::histogram) pixels += p.work_items * p.instances;
        if (p.kernel == Kernel::rs) groups += p.work_items * p.instances;
        if (p.kernel == Kernel::merge) merges += p.instances;
        check(p.dynamic_bytes >= p.required_bytes && p.dynamic_bytes <= p.limits.max_dynamic_bytes,
              "invalid scratch size");
        if (p.work_items) check(p.active_blocks_per_sm && p.theoretical_occupancy <= 1, "invalid occupancy");
    }
    check(pixels == image.pixels().size() && groups == base.raw.rs.groups, "incomplete chunk coverage");
    const auto partial = run.launches.front().tuning.aggregation == Aggregation::partial;
    check(merges == (partial ? run.chunks : 0), "incorrect partial merge count");
    check(run.timings.compute_path_ms >= 0 && run.timings.kernels_ms >= 0, "negative time");
}

void trial(const Image& cover, const Options& opts, const char* rate, const std::string& reduction) {
    using application::FixtureService;
    auto generate = backend(opts, Operation::generate);
    auto naive = compute::make_backend("cuda-naive");
    const auto config = FixtureConfig::parse(rate, "42");
    const auto a = FixtureService::generate(cover, config, *naive);
    const auto b = FixtureService::generate(cover, config, *generate);
    require_agreement(a.image, b.image);
    check(a.manifest.experiment_id() == b.manifest.experiment_id(), "wrong experiment");
    auto flags = opts;
    flags["--reduction-strategy"] = reduction;
    auto verify = backend(flags, Operation::verify);
    const auto compare = [&](const Image& image) {
        const auto x = FixtureService::verify(cover, image, a.manifest, *naive);
        const auto y = FixtureService::verify(cover, image, b.manifest, *verify);
        require_agreement(x.counts, y.counts);
        check(x.status == y.status, "fidelity status");
        close(x.ber, y.ber);
        close(x.mse, y.mse);
        close(x.psnr_db, y.psnr_db);
        close(x.changed_fraction, y.changed_fraction);
    };
    compare(b.image);
    auto altered = b.image.pixels();
    altered.front() ^= 1;
    altered.back() ^= 254;
    compare(Image(cover.width(), cover.height(), altered));
    if (verify->device_run()->memory.reuse) {
        check(verify->device_run()->reused_slots == verify->device_run()->memory.streams, "workspace not reused");
    }
}

} // namespace

int main(int argc, char** argv) try {
    int count{};
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && !count)) {
        std::cout << "SKIPPED: CUDA driver or device unavailable\n";
        return 77;
    }
    check(status == cudaSuccess, cudaGetErrorString(status));
    check(argc == 2, "provide fixture directory");
    const auto root = std::filesystem::path(argv[1]);
    const auto known = io::PgmCodec::read(root / "analysis.pgm");
    const auto tiny = io::PgmCodec::read(root / "tiny.pgm");
    const auto odd = synthetic_matrix({"uniform",103,17,42,{}});
    const auto constant = synthetic_matrix({"constant",511,31,{},255});
    for (const auto* name : {"cuda-naive", "cuda-optimized"}) {
        auto worker = compute::make_backend(name);
        Performance p;
        application::AnalysisService::analyze(odd, *worker, &p);
        check(p.cpu.samples.size() == p.repetitions && p.cuda.samples.size() == p.repetitions,
              "incomplete measured CPU/GPU pairs");
        check(p.speedup && *p.speedup > 0 && *p.speedup == *p.cpu.median / *p.cuda.median,
              "expected verified speedup including possible slowdown");
    }
    const Options tiled{{"--traversal","tiled"},{"--tile-width","17"},{"--tile-height","5"},
                        {"--block-dim","7,5"},{"--grid-dim","2,auto"}};
    const Options linear{{"--threads-per-block","3"},{"--num-blocks","2"},{"--elements-per-thread","4"}};
    const Options dense{{"--aggregation-strategy","partial"},{"--partial-histograms","3"},
                        {"--padding","1"},{"--histogram-shared-memory-bytes","8192"},
                        {"--merge-threads-per-block","17"},{"--merge-num-blocks","3"},
                        {"--rs-reduction-strategy","shared"},{"--rs-block-dim","33"}};
    for (const auto& flags : std::vector<Options>{
            {}, tiled, linear, dense, {{"--threads-per-block","1"},{"--num-blocks","1"}},
            {{"--aggregation-strategy","global"},{"--reduction-strategy","thread"},{"--num-blocks","1"}},
            {{"--aggregation-strategy","warp"},{"--subgroup-size","8"},{"--threads-per-block","33"}},
            {{"--host-memory","pinned"},{"--chunk-rows","1"},{"--buffer-reuse","on"}},
            {{"--threads-per-block","3"},{"--num-blocks","2"},{"--reduction-strategy","shared"}},
            {{"--geometry","2d"},{"--block-dim","16,8"},{"--grid-dim","1,1"},{"--partial-histograms","4"}}}) {
        analyze(known, flags);
        analyze(tiny, flags);
        analyze(odd, flags);
        analyze(constant, flags);
    }
    for (auto subgroup : {"2","4","8","16","32"}) {
        analyze(odd, {{"--aggregation-strategy","warp"},{"--subgroup-size",subgroup},
                      {"--geometry","2d"},{"--block-dim","9,7"},{"--grid-dim","1,2"}});
    }
    for (const auto& cfg : std::vector<MatrixConfig>{
            {"binary",256,256,7,{}},{"skewed",43,9,13,{}},{"gradient",42,1,{},{}},
            {"checkerboard",1,37,{},{}},{"constant",512,512,{},0}}) {
        analyze(synthetic_matrix(cfg),dense);
    }
    auto multi = Options{{"--streams","2"},{"--transfer-strategy","async"},{"--host-memory","pinned"},
                         {"--buffer-reuse","on"},{"--chunk-rows","4"}};
    analyze(odd, multi);
    trial(odd, multi, "0.137", "shared");
    auto opt = backend(multi, Operation::analyze);
    const auto engines = opt->device_run()->limits.copy_engines;
    if (engines) {
        multi["--overlap"] = "on";
        auto combined = multi;
        combined.insert(dense.begin(), dense.end());
        combined.insert(tiled.begin(), tiled.end());
        analyze(odd, combined);
        trial(odd, multi, "1", "shuffle");
    } else {
        std::cout << "No copy engines. Overlap request unavailable.\n";
    }

    // One instance, different inputs, multiple waves and growth of both slabs.
    opt->analyze_raw(odd);
    require_agreement(opt->analyze_raw(synthetic_matrix({"constant",103,17,{},0})),
                      compute::make_backend("cpu")->analyze_raw(synthetic_matrix({"constant",103,17,{},0})));
    check(opt->device_run()->reused_slots == 2, "expected two retained slots");
    require_agreement(opt->analyze_raw(constant),compute::make_backend("cpu")->analyze_raw(constant));
    check(!opt->device_run()->reused_slots, "expected reallocation");
    trial(known, linear, "0", "thread");
    trial(tiny, tiled, "0.5", "shared");
    trial(odd, tiled, "1", "shuffle");

    const Image black(70000,1,Image::Pixels(70000,0));
    const Image white(70000,1,Image::Pixels(70000,255));
    const auto control = FixtureConfig::parse("0","0");
    auto v = backend({{"--threads-per-block","33"},{"--num-blocks","1"}}, Operation::verify);
    check(v->verify_fixture(black,white,control).squared_error_sum == 4551750000ULL, "wide SSE");
    test::expect_error<InvalidLaunch>("undersized dynamic storage", [&] {
        analyze(known, {{"--shared-memory-bytes","2047"}});
    });
    const auto& limits = opt->device_run()->limits;
    if (limits.optin_shared_bytes >= limits.shared_bytes + 1024) {
        analyze(known, {{"--histogram-shared-memory-bytes",std::to_string(limits.shared_bytes + 1024)}});
    }
    test::expect_error<InvalidLaunch>("oversized dynamic storage", [&] {
        const auto cap = std::max(limits.shared_bytes, limits.optin_shared_bytes);
        analyze(known, {{"--shared-memory-bytes",std::to_string(cap+1)}});
    });
    test::expect_error<InvalidLaunch>("overcommitted streams", [&] { analyze(tiny, multi); });
    std::cout << "M05: optimized kernels agree with serial CPU and naive CUDA on device 0\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
