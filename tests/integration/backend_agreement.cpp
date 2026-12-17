#include "check.hpp"
#include "stegano/application/analysis_service.hpp"
#include "stegano/application/fixture_service.hpp"
#include "stegano/compute/cpu_serial_backend.hpp"
#include "stegano/domain/matrix.hpp"
#include "stegano/io/pgm_codec.hpp"
#include "stegano/statistics/result_comparator.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>

using namespace stegano;
using namespace stegano::domain;
using namespace stegano::execution;
using application::AnalysisService;
using application::FixtureService;
using test::check;

namespace {

std::unique_ptr<compute::IComputeBackend> gpu(Options flags, Operation operation) {
    flags["--backend"] = "cuda-naive";
    return compute::make_backend(parse_config(flags, operation));
}

void close(std::optional<double> a, std::optional<double> b, const char* field) {
    check(a.has_value() == b.has_value(), field);
    if (a) check(std::abs(*a - *b) <= 1e-12 * std::max(1.0, std::abs(*a)), field);
}

void analyze(const Image& image, const Options& flags) {
    compute::CpuSerialBackend cpu;
    auto backend = gpu(flags, Operation::analyze);
    const auto a = AnalysisService::analyze(image, cpu);
    const auto b = AnalysisService::analyze(image, *backend);
    check(b.backend == "cuda-naive", "unexpected backend");
    statistics::require_agreement(a.raw, b.raw);
    check(a.pairs.support == b.pairs.support && a.pairs.valid_pairs == b.pairs.valid_pairs &&
          a.pairs.sparse_pairs == b.pairs.sparse_pairs && a.chi_square.status == b.chi_square.status &&
          a.chi_square.categories == b.chi_square.categories &&
          a.chi_square.degrees_of_freedom == b.chi_square.degrees_of_freedom &&
          a.rs.status == b.rs.status, "analysis support");
    close(a.pairs.q, b.pairs.q, "Q");
    close(a.chi_square.statistic, b.chi_square.statistic, "statistic");
    close(a.chi_square.p_value, b.chi_square.p_value, "chi-square tail");
    close(a.rs.rate_bpp, b.rs.rate_bpp, "RS rate");
    const auto& plans = backend->device_run()->launches;
    check(plans.size() == 2 && plans[0].work_items == image.pixels().size() &&
          plans[1].work_items == a.raw.rs.groups && (plans[1].blocks == 0) == (image.width() < 4),
          "incorrect launch domains");
}

void trial(const Image& cover, const Options& flags, const char* rate) {
    compute::CpuSerialBackend cpu;
    const auto config = FixtureConfig::parse(rate, "42");
    const auto reference = FixtureService::generate(cover, config, cpu);
    auto generate = gpu(flags, Operation::generate);
    const auto sample = FixtureService::generate(cover, config, *generate);
    statistics::require_agreement(reference.image, sample.image);
    check(reference.manifest.experiment_id() == sample.manifest.experiment_id(), "trial manifest");
    auto verify = gpu(flags, Operation::verify);
    const auto compare = [&](const Image& image) {
        const auto a = FixtureService::verify(cover, image, reference.manifest, cpu);
        const auto b = FixtureService::verify(cover, image, sample.manifest, *verify);
        statistics::require_agreement(a.counts, b.counts);
        check(a.status == b.status, "fidelity status");
        close(a.ber, b.ber, "BER");
        close(a.changed_fraction, b.changed_fraction, "fraction");
        close(a.mse, b.mse, "MSE");
        close(a.psnr_db, b.psnr_db, "PSNR");
    };
    compare(sample.image);
    auto changed = sample.image.pixels();
    changed.front() ^= 1;
    changed.back() ^= 254;
    compare(Image(cover.width(), cover.height(), changed));
    analyze(sample.image, flags);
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
    const auto tiny = io::PgmCodec::read(root / "tiny.pgm");
    const auto known = io::PgmCodec::read(root / "analysis.pgm");
    const auto odd = synthetic_matrix({"uniform",37,11,42,{}});
    const Options spatial{{"--geometry","2d"},{"--block-dim","8,4"}};
    const std::vector<Options> shapes{
        {}, spatial,
        {{"--threads-per-block","3"},{"--num-blocks","2"}},
        {{"--threads-per-block","33"},{"--num-blocks","3"}},
        {{"--threads-per-block","32"},{"--grid-limit","2"}},
        {{"--warps-per-block","4"},{"--num-blocks","1"}},
        {{"--geometry","2d"},{"--block-dim","8,4"},{"--grid-dim","1,1"}},
        {{"--geometry","2d"},{"--block-dim","8,4"},{"--grid-dim","2,auto"}},
        {{"--geometry","2d"},{"--block-dim","16,16"},{"--grid-dim","2,2"}},
        {{"--geometry","2d"},{"--block-dim","32,8"},{"--grid-dim","2,2"}},
        {{"--geometry","2d"},{"--block-dim","8,8"},{"--grid-dim","auto,1"}}
    };
    for (const auto& flags : shapes) {
        analyze(known, flags);
        analyze(tiny, flags);
        analyze(odd, flags);
        trial(tiny, flags, "0.5");
        trial(odd, flags, "0.137");
    }
    trial(tiny, spatial, "0");
    trial(odd, spatial, "1");
    analyze(odd, {{"--histogram-grid-dim","2"},{"--rs-geometry","2d"},
                  {"--rs-block-dim","3,2"},{"--rs-grid-dim","1,2"}});
    for (const auto& config : std::vector<MatrixConfig>{
            {"constant",32,32,{},255},{"gradient",38,1,{},{}},{"checkerboard",39,11,{},{}},
            {"uniform",1,37,42,{}},{"binary",40,19,42,{}},{"skewed",41,23,42,{}}}) {
        analyze(synthetic_matrix(config), spatial);
    }
    for (const auto* threads : {"128","256","512"}) {
        analyze(odd, {{"--threads-per-block",threads},{"--num-blocks","2"}});
    }
    // A changed zero-rate control exercises a squared error sum beyond 32 bits.
    const Image black(70000,1,Image::Pixels(70000,0));
    const Image white(70000,1,Image::Pixels(70000,255));
    compute::CpuSerialBackend cpu;
    const auto clean = FixtureService::generate(black, FixtureConfig::parse("0","0"), cpu);
    auto verify = gpu(spatial, Operation::verify);
    const auto extreme = FixtureService::verify(black, white, clean.manifest, *verify);
    check(extreme.counts.squared_error_sum == 4551750000ULL, "wide SSE");
    const auto& d = verify->device_run()->limits;
    test::expect_error<std::invalid_argument>("unavailable device", [&] {
        gpu({{"--device",std::to_string(count)}}, Operation::analyze);
    });
    test::expect_error<std::invalid_argument>("device block limit", [&] {
        analyze(tiny, {{"--threads-per-block",std::to_string(d.threads_per_block + 1U)}});
    });
    test::expect_error<std::invalid_argument>("device grid limit", [&] {
        analyze(tiny, {{"--geometry","2d"},{"--rs-grid-dim","1," + std::to_string(d.grid.y + 1U)}});
    });
    std::cout << "CUDA device 0: exact CPU agreement for all four kernels and all launch cases\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
