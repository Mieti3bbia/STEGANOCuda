#include "stegano/application/batch_executor.hpp"

#include "stegano/application/analysis_service.hpp"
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

// A worker reserves its entire group before decoding. Partial reservations
// could deadlock two workers trying to fill their respective packed uploads.
class Capacity {
    std::mutex mutex_;
    std::condition_variable changed_;
    std::size_t free_, limit_, peak_{};
public:
    explicit Capacity(std::size_t n) : free_(n), limit_(n) {}
    std::size_t peak() const { return peak_; } // Read only after joining.

    class Group {
        Capacity& pool_;
        std::size_t n_;
    public:
        Group(Capacity& pool, std::size_t n) : pool_(pool), n_(n) {
            std::unique_lock lock(pool_.mutex_);
            pool_.changed_.wait(lock, [&] { return pool_.free_ >= n_; });
            pool_.free_ -= n_;
            pool_.peak_ = std::max(pool_.peak_, pool_.limit_ - pool_.free_);
        }
        Group(const Group&) = delete;
        Group& operator=(const Group&) = delete;
        ~Group() {
            {
                std::lock_guard lock(pool_.mutex_);
                pool_.free_ += n_;
            }
            pool_.changed_.notify_all();
        }
    };
};

// Validate ownership before starting threads. Every writer has a distinct
// worker record and a disjoint set of preallocated, stable result slots.
void assign_owners(const BatchPlan& plan, BatchResult& result) {
    if (!plan.batch_size || plan.workers.empty() || !plan.image_count || plan.image_count != result.jobs.size()) {
        throw std::invalid_argument("invalid batch size, workers or input count");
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

void process_group(const WorkerPlan& plan, const std::vector<ImageJob>& jobs, std::size_t first,
                   std::size_t count, compute::IComputeBackend& backend,
                   WorkerResult& worker, std::vector<JobResult>& results, bool check_now) {
    std::vector<std::size_t> ids;
    std::vector<domain::Image> images;
    for (std::size_t j = first; j < first + count; ++j) {
        const auto id = plan.jobs[j];
        const auto& job = jobs[id];
        try {
            auto image = job.matrix ? domain::synthetic_matrix(*job.matrix) :
                                     io::PgmCodec::read(fs::u8path(job.source));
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
        throw;
    }
}

void run_worker(const WorkerPlan& plan, const std::vector<ImageJob>& jobs, std::size_t group_size,
                Capacity& capacity, WorkerResult& worker, std::vector<JobResult>& results, bool check_now) {
    const auto start = Clock::now();
    try {
        // The CUDA constructor selects the device on this host thread.
        // Backend, streams and persistent buffers are destroyed here too.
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
            process_group(plan, jobs, i, count, *backend, worker, results, check_now);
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

BatchResult BatchExecutor::run(const BatchPlan& plan, const std::vector<ImageJob>& jobs,
                               BatchComparison comparison) {
    if (comparison == BatchComparison::paired) throw std::invalid_argument("batch has not yet been compared");
    BatchResult result;
    result.comparison = comparison;
    result.jobs.resize(jobs.size());
    result.workers.resize(plan.workers.size());
    assign_owners(plan, result);
    Capacity capacity(plan.batch_size);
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
                               result.jobs, comparison == BatchComparison::in_worker);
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
    result.wall_ms = elapsed(start);
    result.peak_in_flight = capacity.peak();
    for (const auto& job : result.jobs) {
        if (job.status == "pending") throw std::logic_error("unaccounted batch result");
        if (job.status == "ok") ++result.succeeded;
    }
    return result;
}

} // namespace stegano::application
