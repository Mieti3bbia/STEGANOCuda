#include "stegano/compute/compute_backend.hpp"
#include "../trial_map.hpp"

#include <cuda_runtime.h>
#include "optimized_pipeline.cuh"
#include "tile_pipeline.cuh"
#include "stegano/statistics/result_comparator.hpp"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace stegano::compute {
namespace {

using namespace execution;
using domain::Image;
using naive::Count;
using naive::Pixel;

using gpu::check;
using gpu::dimensions;

std::string uuid_of(const cudaDeviceProp& p) {
    std::ostringstream uuid;
    uuid << std::hex << std::setfill('0');
    for (unsigned char byte : p.uuid.bytes) {
        uuid << std::setw(2) << static_cast<unsigned>(byte);
    }
    return uuid.str();
}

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

template<class T>
class Buffer {
public:
    explicit Buffer(std::size_t count) {
        if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("invalid CUDA allocation size");
        }
        bytes_ = count * sizeof(T);
        check(cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes_), "cudaMalloc");
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (ptr_) cudaFree(ptr_); }

    T* get() const { return ptr_; }
    void clear() { check(cudaMemset(ptr_, 0, bytes_), "clear device counters"); }
    void upload(const T* src) {
        check(cudaMemcpy(ptr_, src, bytes_, cudaMemcpyHostToDevice), "copy host to device");
    }
    void download(T* dst) const {
        check(cudaMemcpy(dst, ptr_, bytes_, cudaMemcpyDeviceToHost), "copy device to host");
    }
    void release() {
        check(cudaFree(std::exchange(ptr_, nullptr)), "cudaFree");
    }

private:
    T* ptr_{};
    std::size_t bytes_;
};

naive::Domain work(const Launch& plan) { return {plan.columns, plan.rows, plan.spatial}; }

void completed(Kernel kernel) {
    check(cudaGetLastError(), execution::name(kernel));
    check(cudaDeviceSynchronize(), execution::name(kernel));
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
    bool scheduled() const { return config_.tuning[0].schedule != TileSchedule::legacy; }

    void start() {
        started_ = gpu::Clock::now();
        run_.timings = {};
        check(cudaSetDevice(run_.ordinal), "select owning device");
        run_.launches.clear();
        run_.tile_reference_checked = false;
        run_.tile_traces.clear();
    }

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

    template<class Function>
    Launch plan(Kernel k, Function fn, const Image& image) {
        return gpu::plan(config_, run_, k, fn, image.width(), image.height(), 1);
    }

    ExecutionConfig config_;
    DeviceRun run_;
    gpu::Workspace workspace_;
    gpu::Clock::time_point started_;
};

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
    } else if (op == Operation::analyze) {
        gpu::plan(config_, run_, Kernel::histogram, naive::histogram, width, height, 1);
        gpu::plan(config_, run_, Kernel::rs, naive::rs, width, height, 1);
        bytes = checked_sum(n, sizeof(gpu::AnalysisCounters), "analysis allocation");
    } else if (op == Operation::generate) {
        gpu::plan(config_, run_, Kernel::fixture, naive::fixture, width, height, 1);
        bytes = checked_product(n, 3, "trial allocation");
    } else {
        gpu::plan(config_, run_, Kernel::fidelity, naive::fidelity, width, height, 1);
        bytes = checked_sum(checked_product(n, 3, "verification inputs"), sizeof(naive::Fidelity),
                            "verification allocation");
    }
    budget(bytes);
}

domain::RawAnalysis unpack(const gpu::AnalysisCounters& values, const Image& image) {
    domain::RawAnalysis raw;
    // Both paths use the same buffer layout. Reconstruct the named fields
    // once, before AnalysisService compares them with the CPU reference.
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
    const auto n = valid_pixels(image);
    start();
    gpu::AnalysisCounters values{};
    if (scheduled()) {
        values = gpu::tiles::execute(image, config_, run_, workspace_);
    } else if (optimized()) {
        // M05 splits the image into row bands inside gpu::execute. All
        // streams finish and their counts are combined before we return.
        values = gpu::execute({Operation::analyze, image.width(), image.height(), image.pixels().data()},
                              config_, run_, workspace_);
    } else {
        // M04 operates on the entire image. Both launches use the same
        // planner as M05 but update global counters directly.
        const auto hist = plan(Kernel::histogram, naive::histogram, image);
        const auto groups = plan(Kernel::rs, naive::rs, image);
        budget(checked_sum(n, values.size() * sizeof(Count), "analysis allocation"));

        gpu::Events events;
        events.create();
        const auto allocated = gpu::Clock::now();
        Buffer<Pixel> pixels(n);
        Buffer<Count> counters(values.size());
        run_.timings.allocation_ms = gpu::elapsed(allocated);
        events.mark(gpu::upload_begin);
        pixels.upload(image.pixels().data());
        events.mark(gpu::upload_end);
        counters.clear();
        events.mark(gpu::kernels_begin);
        naive::histogram<<<dimensions(hist.grid), dimensions(hist.block)>>>(
            work(hist), pixels.get(), counters.get());
        if (!groups.work_items) events.mark(gpu::kernels_end);
        completed(hist.kernel);
        if (groups.work_items) {
            naive::rs<<<dimensions(groups.grid), dimensions(groups.block)>>>(
                work(groups), pixels.get(), image.width(), counters.get() + gpu::histogram_bins);
            events.mark(gpu::kernels_end);
            completed(groups.kernel);
        }
        events.mark(gpu::download_begin);
        counters.download(values.data());
        events.mark(gpu::download_end);
        events.collect(run_.timings);
        counters.release();
        pixels.release();
    }

    auto raw = unpack(values, image);
    finish();
    return raw;
}

void CudaBackend::check_tiles(const Image& image, const domain::RawAnalysis& result,
                              unsigned warmup, unsigned repeats) {
    if (!scheduled()) return;
    // The paired runner already checked every sample against serial CPU.
    // Use the ordinary M04 backend on this same device as a second reference.
    workspace_.release();
    ExecutionConfig baseline;
    baseline.backend = "cuda-naive";
    baseline.device = config_.device;
    CudaBackend reference(baseline);
    statistics::require_agreement(reference.analyze_raw(image), result);
    if (config_.tuning[0].trace_assignments) {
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
    std::vector<gpu::Job> jobs;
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
    if (optimized()) {
        auto bits = trial_map(cover, config);
        gpu::execute({Operation::generate, cover.width(), cover.height(), cover.pixels().data(), bits.data()},
                     config_, run_, workspace_);
        finish();
        return Image(cover.width(), cover.height(), std::move(bits));
    }
    const auto launch = plan(Kernel::fixture, naive::fixture, cover);
    budget(checked_product(n, 3, "trial allocation"));
    auto bits = trial_map(cover, config);
    gpu::Events events;
    events.create();
    const auto allocated = gpu::Clock::now();
    Buffer<Pixel> input(n), decisions(n), output(n);
    run_.timings.allocation_ms = gpu::elapsed(allocated);
    events.mark(gpu::upload_begin);
    input.upload(cover.pixels().data());
    decisions.upload(bits.data());
    events.mark(gpu::upload_end);
    events.mark(gpu::kernels_begin);
    naive::fixture<<<dimensions(launch.grid), dimensions(launch.block)>>>(
        work(launch), input.get(), decisions.get(), output.get());
    events.mark(gpu::kernels_end);
    completed(launch.kernel);
    events.mark(gpu::download_begin);
    output.download(bits.data());
    events.mark(gpu::download_end);
    events.collect(run_.timings);
    output.release();
    decisions.release();
    input.release();
    finish();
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
    if (optimized()) {
        auto bits = trial_map(cover, config);
        const auto v = gpu::execute({Operation::verify, cover.width(), cover.height(),
                                    cover.pixels().data(), bits.data(), test.pixels().data()},
                                   config_, run_, workspace_);
        finish();
        return {v[0], v[1], v[2], v[3], static_cast<unsigned>(v[4])};
    }
    const auto launch = plan(Kernel::fidelity, naive::fidelity, cover);
    budget(checked_sum(checked_product(n, 3, "verification inputs"), sizeof(naive::Fidelity),
                       "verification allocation"));
    const auto bits = trial_map(cover, config);
    gpu::Events events;
    events.create();
    const auto allocated = gpu::Clock::now();
    Buffer<Pixel> input(n), decisions(n), observed(n);
    Buffer<naive::Fidelity> counts(1);
    run_.timings.allocation_ms = gpu::elapsed(allocated);
    events.mark(gpu::upload_begin);
    input.upload(cover.pixels().data());
    decisions.upload(bits.data());
    observed.upload(test.pixels().data());
    events.mark(gpu::upload_end);
    counts.clear();
    events.mark(gpu::kernels_begin);
    naive::fidelity<<<dimensions(launch.grid), dimensions(launch.block)>>>(
        work(launch), input.get(), decisions.get(), observed.get(), counts.get());
    events.mark(gpu::kernels_end);
    completed(launch.kernel);
    naive::Fidelity raw{};
    events.mark(gpu::download_begin);
    counts.download(&raw);
    events.mark(gpu::download_end);
    events.collect(run_.timings);
    counts.release();
    observed.release();
    decisions.release();
    input.release();
    finish();
    return {raw.bit_errors, raw.unexpected, raw.changed, raw.squared_error, raw.maximum};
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
