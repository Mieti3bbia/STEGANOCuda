#include "stegano/compute/compute_backend.hpp"
#include "../trial_map.hpp"

#include <cuda_runtime.h>
#include "kernels/naive.cuh"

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

void check(cudaError_t code, const char* action) {
    if (code != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(code));
    }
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
    std::ostringstream uuid;
    uuid << std::hex << std::setfill('0');
    for (unsigned char byte : p.uuid.bytes) {
        uuid << std::setw(2) << static_cast<unsigned>(byte);
    }
    result.uuid = uuid.str();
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

dim3 dimensions(Shape s) { return dim3(s.x, s.y, s.z); }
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
        : config_(config), run_(discover(config.device)) {}

    std::string_view name() const noexcept override { return "cuda-naive"; }
    const DeviceRun* device_run() const noexcept override { return &run_; }

    domain::RawAnalysis analyze_raw(const Image& image) override;
    Image generate_fixture(const Image& cover, domain::FixtureConfig config) override;
    domain::RawFidelity verify_fixture(const Image& cover, const Image& test,
                                       domain::FixtureConfig config) override;

private:
    void start() {
        check(cudaSetDevice(run_.ordinal), "select owning device");
        run_.launches.clear();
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
        cudaFuncAttributes attrs{};
        check(cudaFuncGetAttributes(&attrs, fn), execution::name(k));
        const KernelLimits limits{unsigned(attrs.maxThreadsPerBlock), unsigned(attrs.numRegs),
                                  attrs.sharedSizeBytes, unsigned(attrs.maxDynamicSharedSizeBytes)};
        auto launch = resolve(config_, k, image.width(), image.height(), run_.limits, limits,
            [fn](unsigned threads) {
                int blocks{};
                check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, int(threads), 0),
                      "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
                return static_cast<unsigned>(blocks);
            });
        run_.launches.push_back(launch);
        return launch;
    }

    ExecutionConfig config_;
    DeviceRun run_;
};

domain::RawAnalysis CudaBackend::analyze_raw(const Image& image) {
    const auto n = valid_pixels(image);
    start();
    // Resolve both requests before any kernel can run.
    const auto hist = plan(Kernel::histogram, naive::histogram, image);
    const auto groups = plan(Kernel::rs, naive::rs, image);
    constexpr std::size_t bins = 256;
    constexpr std::size_t length = bins + 4 * 3;
    budget(checked_sum(n, length * sizeof(Count), "analysis allocation"));

    Buffer<Pixel> pixels(n);
    Buffer<Count> counters(length);
    pixels.upload(image.pixels().data());
    counters.clear();
    naive::histogram<<<dimensions(hist.grid), dimensions(hist.block)>>>(
        work(hist), pixels.get(), counters.get());
    completed(hist.kernel);
    if (groups.work_items) {
        naive::rs<<<dimensions(groups.grid), dimensions(groups.block)>>>(
            work(groups), pixels.get(), image.width(), counters.get() + bins);
        completed(groups.kernel);
    }
    Count values[length]{};
    counters.download(values);
    counters.release();
    pixels.release();

    domain::RawAnalysis raw;
    std::copy_n(values, bins, raw.histogram.begin());
    const auto triple = [&](unsigned offset) {
        const auto* v = values + bins + offset;
        return domain::RsTally{v[0], v[1], v[2]};
    };
    raw.rs = {groups.work_items, triple(0), triple(3), triple(6), triple(9)};
    return raw;
}

Image CudaBackend::generate_fixture(const Image& cover, domain::FixtureConfig config) {
    const auto n = valid_pixels(cover);
    start();
    const auto launch = plan(Kernel::fixture, naive::fixture, cover);
    budget(checked_product(n, 3, "trial allocation"));
    auto bits = trial_map(cover, config);
    Buffer<Pixel> input(n), decisions(n), output(n);
    input.upload(cover.pixels().data());
    decisions.upload(bits.data());
    naive::fixture<<<dimensions(launch.grid), dimensions(launch.block)>>>(
        work(launch), input.get(), decisions.get(), output.get());
    completed(launch.kernel);
    output.download(bits.data());
    output.release();
    decisions.release();
    input.release();
    return Image(cover.width(), cover.height(), std::move(bits));
}

domain::RawFidelity CudaBackend::verify_fixture(const Image& cover, const Image& test,
                                                 domain::FixtureConfig config) {
    const auto n = valid_pixels(cover);
    if (valid_pixels(test) != n || cover.width() != test.width() || cover.height() != test.height()) {
        throw std::invalid_argument("incompatible image dimensions");
    }
    start();
    const auto launch = plan(Kernel::fidelity, naive::fidelity, cover);
    budget(checked_sum(checked_product(n, 3, "verification inputs"), sizeof(naive::Fidelity),
                       "verification allocation"));
    const auto bits = trial_map(cover, config);
    Buffer<Pixel> input(n), decisions(n), observed(n);
    Buffer<naive::Fidelity> counts(1);
    input.upload(cover.pixels().data());
    decisions.upload(bits.data());
    observed.upload(test.pixels().data());
    counts.clear();
    naive::fidelity<<<dimensions(launch.grid), dimensions(launch.block)>>>(
        work(launch), input.get(), decisions.get(), observed.get(), counts.get());
    completed(launch.kernel);
    naive::Fidelity raw{};
    counts.download(&raw);
    counts.release();
    observed.release();
    decisions.release();
    input.release();
    return {raw.bit_errors, raw.unexpected, raw.changed, raw.squared_error, raw.maximum};
}

} // namespace

std::unique_ptr<IComputeBackend> make_cuda_backend(const ExecutionConfig& config) {
    return std::make_unique<CudaBackend>(config);
}

} // namespace stegano::compute
