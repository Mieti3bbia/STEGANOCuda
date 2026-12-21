// Punto di ingresso CUDA. Il codice in questo file gira sulla CPU.
// Segui analyze_raw() per confrontare i tre percorsi sullo stesso input.
// Le chiamate con <<<...>>> sono nelle pipeline. I corpi dei kernel sono
// in kernels/naive.cuh, kernels/optimized.cuh e kernels/scheduled.cuh.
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

// L'ordinale identifica una GPU tra quelle visibili al processo. L'UUID
// permette di controllare che due prove abbiano usato la stessa scheda.
// I limiti letti qui vengono combinati con quelli del singolo kernel.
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

    // Ogni worker seleziona il proprio dispositivo sul thread chiamante.
    // Azzeriamo le misure e le assegnazioni della prova precedente, ma
    // conserviamo il workspace se il riuso è abilitato.
    void start() {
        started_ = gpu::Clock::now();
        run_.timings = {};
        check(cudaSetDevice(run_.ordinal), "select owning device");
        run_.launches.clear();
        run_.tile_reference_checked = false;
        run_.tile_traces.clear();
    }

    // compute_path_ms misura il percorso del backend con l'orologio host.
    // BenchmarkRunner misura anche l'interpretazione statistica successiva.
    // Gli eventi CUDA separano invece copie e kernel nei singoli stream.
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

    // La stessa pianificazione viene eseguita da preview() e dai comandi
    // diretti. Il controllo della memoria precede le allocazioni effettive.
    void prepare_naive(Operation op, std::size_t width, std::size_t height, std::size_t pixels) {
        budget(gpu::naive_pipeline::prepare(op, config_, run_, width, height, pixels));
    }

    ExecutionConfig config_;
    DeviceRun run_;
    gpu::Workspace workspace_;
    gpu::Clock::time_point started_;
};

// Anteprima del benchmark. Con le sole dimensioni si possono controllare
// geometria, risorse e memoria prima di inviare lavoro alla GPU.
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
    // Stesso layout per tutte le varianti. Le quattro terne RS sono, in
    // ordine, +M e -M sull'immagine originale, poi +M e -M con gli LSB
    // invertiti. L'istogramma comprende anche i pixel esclusi da RS.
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
        // M08B · Una sola immagine e uno stream. Cambiamo l'assegnazione
        // delle tile ai blocchi mantenendo il calcolo locale di M05.
        values = gpu::tiles::execute(image, config_, run_, workspace_);
    } else if (optimized()) {
        // M05 · Ogni fascia contiene righe intere. Gli stream possono
        // avanzare in parallelo e la CPU somma i risultati delle fasce.
        values = gpu::execute({Operation::analyze, image.width(), image.height(), image.pixels().data()},
                              config_, run_, workspace_);
    } else {
        // M04 · Un solo trasferimento dell'immagine, due kernel con
        // contatori globali e un'unica copia dei risultati verso la CPU.
        prepare_naive(Operation::analyze, image.width(), image.height(), n);
        gpu::naive_pipeline::analyze(image, run_, values);
    }

    auto raw = unpack(values, image);
    finish();
    return raw;
}

void CudaBackend::check_tiles(const Image& image, const domain::RawAnalysis& result,
                              unsigned warmup, unsigned repeats) {
    if (!scheduled()) return;
    // AnalysisService arriva qui dopo le misure e il confronto con la CPU.
    // Liberiamo la memoria prima del controllo M04 sulla stessa scheda.
    // Se richiesto, un altro lancio registra i proprietari delle tile.
    // L'ordine di prelievo dalla coda può cambiare a ogni lancio.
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
    // M06 · Il worker ha già ricevuto le immagini assegnate alla sua GPU.
    // Raggruppare le copie mantiene una coppia istogramma/RS per immagine.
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
    // Il seme ha lo stesso significato su CPU e GPU. Costruiamo la mappa
    // prima del lancio, indipendentemente da quanti thread userà il kernel.
    auto bits = trial_map(cover, config);
    if (optimized()) {
        gpu::execute({Operation::generate, cover.width(), cover.height(), cover.pixels().data(), bits.data()},
                     config_, run_, workspace_);
        finish();
    } else {
        // Come nella versione M04, la distruzione degli eventi segue finish().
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
