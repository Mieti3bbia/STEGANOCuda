// CUDA entry point. This file runs on the CPU. Follow analyze_raw() to compare three paths for
// the same input. The pipelines contain the <<<...>>> calls. The kernel bodies live in
// kernels/naive.cuh, kernels/optimized.cuh and kernels/scheduled.cuh.
#include "stegano/compute/compute_backend.hpp"
#include "../trial_map.hpp"

#include "naive_pipeline.cuh"
#include "optimized_pipeline.cuh"
#include "tile_pipeline.cuh"
#include "stegano/statistics/result_comparator.hpp"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace stegano::compute {
namespace {

using namespace execution;
using domain::Image;
using gpu::check;

std::string uuid_of(const cudaDeviceProp& p) {
    std::ostringstream uuid;
    uuid << std::hex << std::setfill('0');
    for (unsigned char byte : p.uuid.bytes) {
        uuid << std::setw(2) << static_cast<unsigned>(byte);
    }
    return uuid.str();
}

// The ordinal identifies one GPU visible to this process. Use the UUID to check whether two runs
// used the same card. The planner combines device limits with the limits of each compiled
// kernel.
DeviceRun discover(int ordinal) {
    DeviceRun result;
    result.ordinal = ordinal;
    check(cudaGetDeviceCount(&result.visible_devices), "cudaGetDeviceCount");
    if (ordinal < 0 || ordinal >= result.visible_devices) {
        throw std::invalid_argument("unavailable CUDA device " + std::to_string(ordinal) +
                                    ", visible count " + std::to_string(result.visible_devices));
    }
    check(cudaSetDevice(ordinal), "cudaSetDevice");
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, ordinal), "cudaGetDeviceProperties");
    result.model = p.name;
    result.major = p.major;
    result.minor = p.minor;
    result.sm_count = p.multiProcessorCount;
    result.uuid = uuid_of(p);
    check(cudaDriverGetVersion(&result.driver), "cudaDriverGetVersion");
    check(cudaRuntimeGetVersion(&result.runtime), "cudaRuntimeGetVersion");
    result.toolkit = CUDART_VERSION;
    auto& d = result.limits;
    d.block = {unsigned(p.maxThreadsDim[0]), unsigned(p.maxThreadsDim[1]), unsigned(p.maxThreadsDim[2])};
    d.grid = {unsigned(p.maxGridSize[0]), unsigned(p.maxGridSize[1]), unsigned(p.maxGridSize[2])};
    d.threads_per_block = static_cast<unsigned>(p.maxThreadsPerBlock);
    d.threads_per_sm = static_cast<unsigned>(p.maxThreadsPerMultiProcessor);
    d.warp_size = static_cast<unsigned>(p.warpSize);
    d.shared_bytes = p.sharedMemPerBlock;
    d.copy_engines = static_cast<unsigned>(p.asyncEngineCount);
    d.optin_shared_bytes = p.sharedMemPerBlockOptin;
    return result;
}

std::size_t valid_pixels(const Image& image) {
    const auto n = Image::checked_pixel_count(image.width(), image.height());
    if (n != image.pixels().size()) throw std::invalid_argument("incomplete CUDA input image");
    return n;
}

class CudaBackend final : public IComputeBackend {
public:
    explicit CudaBackend(const ExecutionConfig& config)
        : config_(config), run_(discover(config.device)), workspace_(config.device) {}

    std::string_view name() const noexcept override { return config_.backend; }
    const DeviceRun* device_run() const noexcept override { return &run_; }
    void preview(Operation op, std::size_t width, std::size_t height) override;

    domain::RawAnalysis analyze_raw(const Image& image) override;
    void check_tiles(const Image&, const domain::RawAnalysis&, unsigned, unsigned) override;
    std::vector<domain::RawAnalysis> analyze_packed(const std::vector<Image>& images) override;
    Image generate_fixture(const Image& cover, domain::FixtureConfig config) override;
    domain::RawFidelity verify_fixture(const Image& cover, const Image& test,
                                       domain::FixtureConfig config) override;

private:
    bool optimized() const { return config_.backend == "cuda-optimized"; }
    bool scheduled() const { return config_.uses_tile_schedule(); }

    // Each worker selects a device on its calling thread. Reset previous measurements and
    // assignments, keeping the workspace if reuse is enabled.
    void start() {
        started_ = gpu::Clock::now();
        run_.timings = {};
        check(cudaSetDevice(run_.ordinal), "select owning device");
        run_.launches.clear();
        run_.tile_reference_checked = false;
        run_.tile_traces.clear();
    }

    // compute_path_ms uses the host clock to time the backend. BenchmarkRunner also includes the
    // subsequent statistical interpretation. CUDA events measure copies and kernels within
    // individual streams.
    void finish() {
        run_.timings.compute_path_ms = gpu::elapsed(started_);
    }

    void budget(std::uint64_t bytes) {
        std::size_t free{}, total{};
        check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
        run_.total_memory = total;
        run_.free_memory = free;
        run_.allocation_bytes = bytes;
        if (bytes > free) {
            throw std::runtime_error("device " + std::to_string(run_.ordinal) +
                " needs " + std::to_string(bytes) + " bytes, available " + std::to_string(free));
        }
    }

    // Both preview() and direct commands use this plan. Check the memory budget before making
    // any allocations.
    void prepare_naive(Operation op, std::size_t width, std::size_t height, std::size_t pixels) {
        budget(gpu::naive_pipeline::prepare(op, config_, run_, width, height, pixels));
    }

    ExecutionConfig config_;
    DeviceRun run_;
    gpu::Workspace workspace_;
    gpu::Clock::time_point started_;
};

// Benchmark preview. The image dimensions alone suffice to check geometry, resources and memory
// before submitting work to the GPU.
void CudaBackend::preview(Operation op, std::size_t width, std::size_t height) {
    start();
    const auto n = Image::checked_pixel_count(width, height);
    std::uint64_t bytes{};
    if (scheduled()) {
        if (op != Operation::analyze) throw InvalidLaunch("tile scheduling requires analyze");
        bytes = gpu::tiles::prepare(config_, run_, width, height, true);
    } else if (optimized()) {
        const auto p = gpu::prepare_pipeline({op, width, height, nullptr}, config_, run_);
        bytes = checked_product(p.device_bytes, config_.memory.streams, "device workspace");
        run_.staging_bytes = checked_product(p.pinned_bytes, config_.memory.streams, "pinned staging");
    } else {
        prepare_naive(op, width, height, n);
        return;
    }
    budget(bytes);
}

domain::RawAnalysis unpack(const gpu::AnalysisCounters& values, const Image& image) {
    domain::RawAnalysis raw;
    // All variants share the same layout. The four RS triples represent +M and -M on the
    // original image, followed by +M and -M with all LSBs inverted. The histogram also includes
    // pixels that RS skips.
    std::copy_n(values.data(), gpu::histogram_bins, raw.histogram.begin());
    const auto triple = [&](unsigned offset) {
        const auto* v = values.data() + gpu::histogram_bins + offset;
        return domain::RsTally{v[0], v[1], v[2]};
    };
    raw.rs = {(image.width() / domain::RsCounts::group_width) * image.height(),
              triple(0), triple(3), triple(6), triple(9)};
    return raw;
}

domain::RawAnalysis CudaBackend::analyze_raw(const Image& image) {
    // The BACKEND selection in section 06c reaches this point after parse_config. Any
    // GPU_SCHEDULE other than stride selects the scheduled branch of the optimized backend. Test
    // it first because optimized() is also true in that case. Resolve BLOCKS and
    // THREADS_PER_BLOCK separately when preparing each kernel launch.
    const auto n = valid_pixels(image);
    start();
    gpu::AnalysisCounters values{};
    if (scheduled()) {
        // M08B uses one image and one stream. Vary tile assignment to blocks while keeping the
        // local computation from M05.
        values = gpu::tiles::execute(image, config_, run_, workspace_);
    } else if (optimized()) {
        // M05 splits the image into bands of whole rows. Streams can progress concurrently and
        // the CPU sums the results of the bands.
        values = gpu::execute({Operation::analyze, image.width(), image.height(), image.pixels().data()},
                              config_, run_, workspace_);
    } else {
        // M04 transfers the image once, runs two kernels with global counters and copies the
        // results back to the CPU in one transfer.
        prepare_naive(Operation::analyze, image.width(), image.height(), n);
        gpu::naive_pipeline::analyze(image, run_, values);
    }

    // All device-to-host copies have completed. Convert CUDA counters to the CPU layout for
    // comparison before computing Q, chi-square and the RS estimate. run_ retains the effective
    // plan.
    auto raw = unpack(values, image);
    finish();
    return raw;
}

void CudaBackend::check_tiles(const Image& image, const domain::RawAnalysis& result,
                              unsigned warmup, unsigned repeats) {
    if (!scheduled()) return;
    // AnalysisService calls this after timing and CPU comparison. Release memory before running
    // the M04 check on the same card. An optional extra launch records tile ownership. The queue
    // order can change between launches.
    workspace_.release();
    ExecutionConfig baseline;
    baseline.backend = "cuda-naive";
    baseline.device = config_.device;
    CudaBackend reference(baseline);
    statistics::require_agreement(reference.analyze_raw(image), result);
    if (config_.tuning_for(Kernel::histogram).trace_assignments) {
        const auto traced = gpu::tiles::diagnose(image, run_, warmup, repeats);
        statistics::require_agreement(result, unpack(traced, image));
    }
    run_.tile_reference_checked = true;
}

std::vector<domain::RawAnalysis> CudaBackend::analyze_packed(const std::vector<Image>& images) {
    if (scheduled()) throw InvalidLaunch("tile scheduling requires single-image analyze");
    if (!optimized() || images.empty() || config_.memory.streams != 1 ||
        config_.memory.chunk_rows || config_.memory.asynchronous) {
        throw InvalidLaunch("batched transfers require cuda-optimized, one synchronous stream and whole images");
    }
    start();
    // The M06 worker has received the images assigned to its GPU. Packing their transfers
    // preserves separate histogram and RS counts for each image.
    std::vector<gpu::Job> jobs;
    jobs.reserve(images.size());
    for (const auto& image : images) {
        valid_pixels(image);
        jobs.push_back({Operation::analyze, image.width(), image.height(), image.pixels().data()});
    }
    const auto values = gpu::execute_packed(jobs, config_, run_, workspace_);
    std::vector<domain::RawAnalysis> results;
    results.reserve(images.size());
    for (std::size_t i = 0; i < images.size(); ++i) results.push_back(unpack(values.at(i), images[i]));
    finish();
    return results;
}

Image CudaBackend::generate_fixture(const Image& cover, domain::FixtureConfig config) {
    const auto n = valid_pixels(cover);
    start();
    if (!optimized()) prepare_naive(Operation::generate, cover.width(), cover.height(), n);
    // The seed has the same meaning on CPU and GPU. Build the map before launch, independently
    // of the number of threads the kernel uses.
    auto bits = trial_map(cover, config);
    if (optimized()) {
        gpu::execute({Operation::generate, cover.width(), cover.height(), cover.pixels().data(), bits.data()},
                     config_, run_, workspace_);
        finish();
    } else {
        // As in M04, event destruction follows finish().
        gpu::Events events;
        gpu::naive_pipeline::generate(cover, bits, run_, events);
        finish();
    }
    return Image(cover.width(), cover.height(), std::move(bits));
}

domain::RawFidelity CudaBackend::verify_fixture(const Image& cover, const Image& test,
                                                domain::FixtureConfig config) {
    const auto n = valid_pixels(cover);
    if (valid_pixels(test) != n || cover.width() != test.width() || cover.height() != test.height()) {
        throw std::invalid_argument("incompatible image dimensions");
    }
    start();
    domain::checked_fidelity_size(cover.width(), cover.height());
    if (!optimized()) prepare_naive(Operation::verify, cover.width(), cover.height(), n);
    auto bits = trial_map(cover, config);
    if (optimized()) {
        const auto v = gpu::execute({Operation::verify, cover.width(), cover.height(),
                                    cover.pixels().data(), bits.data(), test.pixels().data()},
                                   config_, run_, workspace_);
        finish();
        return {v[0], v[1], v[2], v[3], static_cast<unsigned>(v[4])};
    }
    gpu::Events events;
    const auto raw = gpu::naive_pipeline::verify(cover, test, bits, run_, events);
    finish();
    return raw;
}

} // namespace

std::vector<execution::DeviceIdentity> visible_devices() {
    int count{};
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice) return {};
    gpu::check(status, "discover visible CUDA devices");
    std::vector<execution::DeviceIdentity> devices;
    for (int id = 0; id < count; ++id) {
        cudaDeviceProp p{};
        char pci[32]{};
        int mode{};
        gpu::check(cudaGetDeviceProperties(&p, id), "query CUDA device identity");
        gpu::check(cudaDeviceGetPCIBusId(pci, sizeof(pci), id), "query CUDA PCI address");
        gpu::check(cudaDeviceGetAttribute(&mode, cudaDevAttrComputeMode, id), "query CUDA compute mode");
        devices.push_back({uuid_of(p), pci, mode != cudaComputeModeProhibited});
    }
    return devices;
}

std::unique_ptr<IComputeBackend> make_cuda_backend(const ExecutionConfig& config) {
    return std::make_unique<CudaBackend>(config);
}

} // namespace stegano::compute
