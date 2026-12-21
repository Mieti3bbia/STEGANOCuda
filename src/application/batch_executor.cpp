#include "stegano/application/batch_executor.hpp"

#include "stegano/application/analysis_service.hpp"
#include "stegano/compute/cpu_serial_backend.hpp"
#include "stegano/io/pgm_codec.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <thread>
#include <utility>

namespace stegano::application {
namespace {

using Clock = std::chrono::steady_clock;
using execution::BatchPlan;
using execution::WorkerPlan;
namespace fs = std::filesystem;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Il limite di immagini in volo è comune a tutti i worker. Prenotando l'intero gruppo prima di
// decodificarlo evitiamo che due worker, ognuno con una prenotazione parziale, attendano a
// vicenda gli ultimi posti necessari a riempire il trasferimento.
class Capacity {
    std::mutex mutex_;
    std::condition_variable changed_;
    std::size_t free_, limit_, peak_{};
    std::size_t live_bytes_{}, peak_bytes_{};
public:
    explicit Capacity(std::size_t n) : free_(n), limit_(n) {}
    std::size_t peak() const { return peak_; } // Read only after joining.
    std::size_t peak_bytes() const { return peak_bytes_; }

    class Group {
        Capacity& pool_;
        std::size_t n_, bytes_{};
    public:
        Group(Capacity& pool, std::size_t n, double* wait = nullptr) : pool_(pool), n_(n) {
            std::unique_lock lock(pool_.mutex_);
            if (pool_.free_ < n_) {
                const auto start = Clock::now();
                pool_.changed_.wait(lock, [&] { return pool_.free_ >= n_; });
                if (wait) *wait += elapsed(start);
            }
            pool_.free_ -= n_;
            pool_.peak_ = std::max(pool_.peak_, pool_.limit_ - pool_.free_);
        }
        void decoded(std::size_t bytes) {
            std::lock_guard lock(pool_.mutex_);
            bytes_ += bytes;
            pool_.live_bytes_ += bytes;
            pool_.peak_bytes_ = std::max(pool_.peak_bytes_, pool_.live_bytes_);
        }
        Group(const Group&) = delete;
        Group& operator=(const Group&) = delete;
        ~Group() {
            {
                std::lock_guard lock(pool_.mutex_);
                pool_.free_ += n_;
                pool_.live_bytes_ -= bytes_;
            }
            pool_.changed_.notify_all();
        }
    };
};

// Controlliamo chi può scrivere i risultati prima di avviare i thread. Ogni worker ha il
// proprio record e gli ID indicizzano posizioni preallocate che rimangono stabili.
void assign_owners(const BatchPlan& plan, BatchResult& result) {
    if (!plan.batch_size || plan.workers.empty() || !plan.image_count || plan.image_count != result.jobs.size()) {
        throw std::invalid_argument("invalid batch size, workers or input count");
    }
    if (plan.threaded()) {
        const auto& cpu = plan.workers.front().config.cpu;
        cpu.validate();
        if (cpu.threads != plan.workers.size() || cpu.schedule() != plan.schedule)
            throw std::invalid_argument("inconsistent CPU batch policy");
        for (std::size_t i = 0; i < plan.workers.size(); ++i) {
            const auto& w = plan.workers[i];
            if (w.device || w.batched || w.config.backend != "cpu-threaded" ||
                w.config.cpu.chunk_size != cpu.chunk_size || w.config.cpu.threads != cpu.threads ||
                w.config.cpu.dynamic != cpu.dynamic)
                throw std::invalid_argument("inconsistent CPU worker");
            if (cpu.dynamic) {
                if (!w.jobs.empty()) throw std::invalid_argument("unexpected dynamic preassignment");
            } else {
                const auto [first, last] = cpu.range(plan.image_count, i);
                if (last - first != w.jobs.size()) throw std::invalid_argument("invalid static range");
                for (auto id = first; id < last; ++id) {
                    if (w.jobs[id - first] != id) throw std::invalid_argument("invalid static assignment");
                }
            }
        }
        return;
    }
    std::vector<bool> assigned(result.jobs.size());
    std::set<int> ordinals;
    std::set<std::string> uuids, buses;
    for (std::size_t w = 0; w < plan.workers.size(); ++w) {
        const auto& worker = plan.workers[w];
        if (worker.device && (!ordinals.insert(worker.config.device).second ||
            !uuids.insert(worker.device->uuid).second || !buses.insert(worker.device->pci_bus_id).second)) {
            throw std::invalid_argument("duplicate physical GPU in batch assignment");
        }
        for (auto id : worker.jobs) {
            if (id >= assigned.size() || assigned[id]) throw std::invalid_argument("invalid or duplicate batch job");
            assigned[id] = true;
            result.jobs[id].worker = w;
        }
    }
    if (std::find(assigned.begin(), assigned.end(), false) != assigned.end()) {
        throw std::invalid_argument("incomplete batch assignment");
    }
}

void fail(JobResult& job, const char* status, const std::string& message) {
    job.status = status;
    job.error = message;
}

void process_group(const WorkerPlan& plan, const std::vector<ImageJob>& jobs, const std::size_t* job_ids,
                   std::size_t count, compute::IComputeBackend& backend,
                   WorkerResult& worker, std::vector<JobResult>& results, bool check_now,
                   Capacity::Group* cpu_slot = nullptr) {
    std::vector<std::size_t> ids;
    std::vector<domain::Image> images;
    for (std::size_t j = 0; j < count; ++j) {
        const auto id = job_ids[j];
        const auto& job = jobs[id];
        try {
            auto image = job.matrix ? domain::synthetic_matrix(*job.matrix) :
                                     io::PgmCodec::read(fs::u8path(job.source));
            if (cpu_slot) {
                cpu_slot->decoded(image.pixels().size());
                worker.pixels += image.pixels().size();
            }
            results[id].raster = domain::raster_id(image);
            images.push_back(std::move(image));
            ids.push_back(id);
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception& e) {
            fail(results[id], "input_error", e.what());
        }
    }
    if (ids.empty()) return;

    try {
        auto analyses = AnalysisService::analyze_group(images, backend, plan.batched, check_now);
        if (const auto* device = backend.device_run()) worker.transfers.push_back({ids, *device});
        for (std::size_t j = 0; j < ids.size(); ++j) {
            auto& target = results[ids[j]];
            target.analysis = std::move(analyses.at(j));
            if (cpu_slot) target.analysis->backend = "cpu-threaded";
            target.status = "ok";
            worker.completed.push_back(ids[j]);
        }
    } catch (const execution::InvalidLaunch& e) {
        // Shape-dependent errors are detected before launching the group.
        for (auto id : ids) fail(results[id], "invalid_launch", e.what());
    } catch (const std::exception& e) {
        // A runtime error may poison the CUDA context. Do not retry on a
        // different device or label a later job on this worker successful.
        for (auto id : ids) fail(results[id], "compute_error", e.what());
        if (!cpu_slot) throw;
    }
}

// One team owns the collection. Each worker processes an image serially,
// so p workers do not create p additional nested teams. IDs index stable
// result slots even if completion order differs from input order.
void run_cpu_batch(const BatchPlan& plan, const std::vector<ImageJob>& jobs,
                   Capacity& capacity, BatchResult& result) {
    const auto& cpu = plan.workers.front().config.cpu;
    result.cpu_stage = execution::run_cpu_stage(cpu, jobs.size(), "batch", "images",
        [&](unsigned w, std::size_t first, std::size_t end) {
            compute::CpuSerialBackend backend;
            auto& worker = result.workers[w];
            for (auto id = first; id < end; ++id) {
                worker.claimed.push_back(id);
                result.jobs[id].worker = w;
                Capacity::Group slot(capacity, 1, &worker.capacity_wait_ms);
                process_group(plan.workers[w], jobs, &id, 1, backend, worker, result.jobs, false, &slot);
            }
        });
    for (std::size_t w = 0; w < result.workers.size(); ++w) {
        auto& worker = result.workers[w];
        worker.wall_ms = result.cpu_stage->workers[w].wall_ms;
        if (!cpu.dynamic && worker.claimed != plan.workers[w].jobs)
            throw std::logic_error("static CPU ownership changed");
    }
    result.wall_ms = result.cpu_stage->wall_ms;
    result.peak_raster_bytes = capacity.peak_bytes();
}

void run_worker(const WorkerPlan& plan, const std::vector<ImageJob>& jobs, std::size_t group_size,
                Capacity& capacity, WorkerResult& worker, std::vector<JobResult>& results, bool check_now) {
    const auto start = Clock::now();
    try {
        // Il costruttore CUDA seleziona la GPU sul thread host corrente. L'ordinale e l'UUID
        // devono corrispondere al piano. Anche gli stream e i buffer persistenti vengono
        // distrutti su questo thread, prima di uscire dal worker.
        auto backend = compute::make_backend(plan.config);
        const auto* device = backend->device_run();
        if (plan.device.has_value() != (device != nullptr) ||
            (device && (device->ordinal != plan.config.device || device->uuid != plan.device->uuid))) {
            throw std::runtime_error("CUDA identity changed after batch planning");
        }
        worker.completed.reserve(plan.jobs.size());
        for (std::size_t i = 0; i < plan.jobs.size();) {
            const auto count = std::min(group_size, plan.jobs.size() - i);
            Capacity::Group reserved(capacity, count);
            process_group(plan, jobs, plan.jobs.data() + i, count, *backend, worker, results, check_now);
            i += count;
        }
    } catch (const std::exception& e) {
        worker.error = e.what();
    } catch (...) {
        worker.error = "unknown batch worker failure";
    }
    worker.wall_ms = elapsed(start);
    for (auto id : plan.jobs) {
        if (results[id].status == "pending") fail(results[id], "worker_error", worker.error);
    }
}

} // namespace

std::vector<ImageJob> ImageJob::synthetic(domain::MatrixConfig config, std::size_t count) {
    domain::validate_matrix(config);
    if (!count || (config.seed && count - 1 > UINT32_MAX - *config.seed)) {
        throw std::invalid_argument("empty batch or --seed + --matrix-count - 1 exceeds UINT32_MAX");
    }
    if (count > std::vector<JobResult>{}.max_size()) throw std::invalid_argument("batch results exceed size_t");
    const auto base = config.seed;
    std::vector<ImageJob> jobs;
    jobs.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (base) config.seed = *base + static_cast<std::uint32_t>(i);
        jobs.push_back({"synthetic-" + config.distribution + "-" + std::to_string(i), config});
    }
    return jobs;
}

std::vector<ImageJob> ImageJob::files(const std::string& path, bool directory, std::size_t limit) {
    const auto input = fs::u8path(path);
    std::vector<ImageJob> jobs;
    if (directory) {
        for (const auto& entry : fs::directory_iterator(input)) {
            auto ext = entry.path().extension().u8string();
            for (auto& ch : ext) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            }
            if (ext == ".pgm" && entry.is_regular_file()) {
                if (jobs.size() >= limit) throw std::length_error("batch exceeds benchmark job budget");
                jobs.push_back({entry.path().u8string(), {}});
            }
        }
        std::sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) { return a.source < b.source; });
    } else {
        std::ifstream list(input);
        if (!list) throw std::runtime_error("cannot open --input-list " + path);
        bool first = true;
        for (std::string line; std::getline(list, line);) {
            if (first && line.rfind("\xef\xbb\xbf", 0) == 0) line.erase(0, 3);
            first = false;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line.find('\0') != std::string::npos) throw std::invalid_argument("NUL in --input-list");
            if (jobs.size() >= limit) throw std::length_error("batch exceeds benchmark job budget");
            jobs.push_back({(input.parent_path() / fs::u8path(line)).u8string(), {}});
        }
        if (list.bad()) throw std::runtime_error("cannot read --input-list " + path);
    }
    return jobs;
}

bool BatchResult::ok() const {
    return succeeded == jobs.size() && std::all_of(workers.begin(), workers.end(),
        [](const auto& worker) { return worker.error.empty(); });
}

// M06 · Un thread host per worker del piano. In modalità packed una GPU riceve più immagini con
// una copia unica, ma mantiene i contatori separati. La capacità condivisa limita le immagini
// contemporaneamente in memoria anche quando i worker hanno velocità diverse.
static void run_assigned(const BatchPlan& plan, const std::vector<ImageJob>& jobs,
                         Capacity& capacity, BatchResult& result) {
    std::vector<std::thread> threads;
    threads.reserve(plan.workers.size());
    const auto active = static_cast<std::size_t>(std::count_if(plan.workers.begin(), plan.workers.end(),
        [](const auto& worker) { return !worker.jobs.empty(); }));
    const auto group_size = std::max<std::size_t>(1, plan.batch_size / active);
    const auto start = Clock::now();
    try {
        for (std::size_t i = 0; i < plan.workers.size(); ++i) {
            try {
                threads.emplace_back([&, i] {
                    const auto& worker = plan.workers[i];
                    run_worker(worker, jobs, worker.batched ? group_size : 1, capacity, result.workers[i],
                               result.jobs, result.comparison == BatchComparison::in_worker);
                });
            } catch (const std::system_error& e) {
                result.workers[i].error = e.what();
                for (auto id : plan.workers[i].jobs) fail(result.jobs[id], "worker_error", e.what());
            }
        }
    } catch (...) {
        for (auto& thread : threads) thread.join();
        throw;
    }
    for (auto& thread : threads) thread.join();
    // La durata complessiva termina dopo il join dell'ultimo worker. Sommare le singole durate
    // conterebbe più volte le porzioni di lavoro che si sovrappongono.
    result.wall_ms = elapsed(start);
}

BatchResult BatchExecutor::run(const BatchPlan& plan, const std::vector<ImageJob>& jobs,
                               BatchComparison comparison) {
    if (comparison == BatchComparison::paired) throw std::invalid_argument("batch has not yet been compared");
    BatchResult result;
    result.comparison = comparison;
    result.jobs.resize(jobs.size());
    result.workers.resize(plan.workers.size());
    assign_owners(plan, result);
    Capacity capacity(plan.batch_size);
    if (plan.threaded()) run_cpu_batch(plan, jobs, capacity, result);
    else run_assigned(plan, jobs, capacity, result);
    result.peak_in_flight = capacity.peak();
    for (const auto& job : result.jobs) {
        if (job.status == "pending") throw std::logic_error("unaccounted batch result");
        if (job.status == "ok") ++result.succeeded;
    }
    return result;
}

} // namespace stegano::application
