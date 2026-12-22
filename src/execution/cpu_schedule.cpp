#include "stegano/execution/cpu_schedule.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace stegano::execution {
namespace {

using Clock = std::chrono::steady_clock;

double ms(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

// A bounded queue of implicit chunk IDs. Saturate at count, even when
// count == SIZE_MAX. The atomic establishes ownership, join publishes results.
class ChunkQueue {
    std::atomic<std::size_t> next_{0};
public:
    std::size_t claim(std::size_t count) {
        // Only one thread can advance next_ from id to id+1. On a failed claim, compare_exchange
        // updates id with the observed value. The sentinel count signals an empty queue and is
        // never incremented.
        auto id = next_.load(std::memory_order_relaxed);
        while (id < count && !next_.compare_exchange_weak(id, id + 1, std::memory_order_relaxed)) {}
        return id;
    }
};

} // namespace

void CpuConfig::validate() const {
    if (!threads || threads > max_threads || !chunk_size)
        throw std::invalid_argument("invalid CPU thread count or chunk size");
}

std::size_t CpuConfig::chunks(std::size_t items) const {
    validate();
    return items / chunk_size + (items % chunk_size != 0);
}

std::pair<std::size_t, std::size_t> CpuConfig::range(std::size_t items, std::size_t worker) const {
    const auto count = chunks(items);
    if (dynamic || worker >= threads) throw std::invalid_argument("invalid static worker");
    // Static scheduling assigns contiguous ranges. For 10 chunks and three threads, the quotas
    // are 4, 3, 3. Clamp the final boundary to the item count even if the last chunk is short or
    // some threads have no work.
    const auto boundary = [&](std::size_t w) {
        const auto id = w * (count / threads) + std::min(w, count % threads);
        return id == count ? items : id * chunk_size;
    };
    return {boundary(worker), boundary(worker + 1)};
}

CpuStage run_cpu_stage(const CpuConfig& config, std::size_t items, std::string_view name,
                       std::string_view unit, const CpuTask& task) {
    const auto start = Clock::now();
    CpuStage stage;
    stage.name = name;
    stage.unit = unit;
    stage.items = items;
    stage.chunks = config.chunks(items);
    if (!items) return stage;
    stage.workers.resize(config.threads);
    stage.owners.resize(std::min(CpuStage::trace_limit, stage.chunks), config.threads);
    std::vector<Clock::time_point> finish(config.threads);
    std::vector<std::exception_ptr> errors(config.threads);
    ChunkQueue queue;
    std::mutex mutex;
    std::condition_variable gate;
    bool released = false, cancelled = false;
    unsigned ready = 0;

    auto worker = [&](unsigned w) {
        // Start together. Otherwise the first thread could drain the entire
        // dynamic queue while the host is still creating its peers.
        {
            std::unique_lock lock(mutex);
            if (++ready == config.threads) gate.notify_all();
            gate.wait(lock, [&] { return released; });
            if (cancelled) return;
        }
        const auto begin = Clock::now();
        CpuWorker stats;
        // Both policies run the same calculation on the same kind of interval. Only the choice
        // of starting index changes.
        auto execute = [&](std::size_t first) {
            const auto last = first + std::min(config.chunk_size, items - first);
            task(w, first, last);
            const auto id = first / config.chunk_size;
            if (id < stage.owners.size()) stage.owners[id] = w;
            stats.items += last - first;
            ++stats.chunks;
            return last;
        };
        try {
            if (config.dynamic) {
                for (;;) {
                    const auto id = queue.claim(stage.chunks);
                    if (id == stage.chunks) break;
                    execute(id * config.chunk_size);
                }
            } else {
                const auto [first, last] = config.range(items, w);
                for (auto i = first; i < last;) i = execute(i);
            }
        } catch (...) {
            errors[w] = std::current_exception();
        }
        finish[w] = Clock::now();
        stats.wall_ms = ms(finish[w] - begin);
        stage.workers[w] = stats;
    };

    std::vector<std::thread> team;
    team.reserve(config.threads);
    try {
        for (unsigned w = 0; w < config.threads; ++w) team.emplace_back(worker, w);
        std::unique_lock lock(mutex);
        gate.wait(lock, [&] { return ready == config.threads; });
        released = true;
    } catch (...) {
        // Never leave a partial team waiting for a thread that failed to start.
        {
            std::lock_guard lock(mutex);
            cancelled = released = true;
        }
        gate.notify_all();
        for (auto& thread : team) thread.join();
        throw;
    }
    gate.notify_all();
    for (auto& thread : team) thread.join();
    // After joining all threads the caller can read their slots. Rethrow any worker exception on
    // the main thread before using the results. Check both chunk and item totals, including the
    // short tail.
    stage.wall_ms = ms(Clock::now() - start);
    const auto latest = *std::max_element(finish.begin(), finish.end());
    std::size_t completed = 0, claims = 0;
    for (unsigned w = 0; w < config.threads; ++w) {
        if (errors[w]) std::rethrow_exception(errors[w]);
        auto& stats = stage.workers[w];
        stats.finish_gap_ms = ms(latest - finish[w]);
        completed += stats.items;
        claims += stats.chunks;
    }
    if (completed != items || claims != stage.chunks)
        throw std::logic_error("incomplete CPU stage");
    return stage;
}

} // namespace stegano::execution
