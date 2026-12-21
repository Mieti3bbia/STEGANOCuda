#include "stegano/execution/performance.hpp"

#include <algorithm>
#include <cmath>

namespace stegano::execution {
namespace {

void summarize_times(WallTimes& times, unsigned expected) {
    if (times.samples.size() != expected) throw std::logic_error("incomplete timing series");
    times.median.reset();
    times.iqr.reset();
    auto sorted = times.samples;
    for (double value : sorted) {
        if (!std::isfinite(value) || value < 0) throw std::runtime_error("invalid wall time");
    }
    std::sort(sorted.begin(), sorted.end());
    // Linear interpolation at (n - 1) * q, with zero-based order statistics.
    const auto quantile = [&](double q) {
        const double index = q * static_cast<double>(sorted.size() - 1);
        const auto lo = static_cast<std::size_t>(index);
        const double fraction = index - static_cast<double>(lo);
        return sorted[lo] + fraction * (sorted[lo + 1] - sorted[lo]);
    };
    times.median = quantile(0.5);
    times.iqr = quantile(0.75) - quantile(0.25);
}

struct Axis {
    std::uint64_t assigned, busiest;
};

std::uint64_t ceil_div(std::uint64_t n, std::uint64_t d) {
    return n / d + (n % d != 0);
}

// Closed form of Mapping::visit. A measurement should never require a
// second traversal of the image or a loop over a potentially huge grid.
Axis distribution(std::uint64_t length, std::uint64_t tile,
                  std::uint64_t blocks, std::uint64_t threads) {
    if (!tile || !blocks || !threads) throw std::logic_error("incomplete launch geometry");
    const auto full = length / tile;
    const auto tail = length % tile;
    // Only the first tile of a block can introduce new threads. Later visits
    // have equal or smaller extents, even on a short manual grid.
    const auto assigned = std::min(full, blocks) * std::min(tile, threads)
                        + (full < blocks ? std::min(tail, threads) : 0);
    // Block zero receives the most complete tiles. It also owns the tail
    // when the complete tiles divide evenly. Thread zero visits the most
    // elements within each tile because local indices start at zero.
    const auto busiest = ceil_div(full, blocks) * ceil_div(tile, threads)
                       + (full % blocks == 0 ? ceil_div(tail, threads) : 0);
    return {assigned, busiest};
}

} // namespace

void Performance::validate() const {
    if (warmup < 1 || warmup > 100) throw std::invalid_argument("--warmup must be in 1..100");
    if (repetitions < 10 || repetitions > 1000) {
        throw std::invalid_argument("measure with --repetitions 10..1000 or use 1 for one diagnostic run");
    }
}

void Performance::summarize() {
    validate();
    speedup.reset();
    strong_scaling_speedup.reset();
    parallel_efficiency.reset();
    summarize_times(cpu, repetitions);
    if (!cpu_threads && cuda.samples.empty()) return;
    auto& target = cpu_threads ? threaded : cuda;
    summarize_times(target, repetitions);
    auto ratio = [&](double baseline) -> std::optional<double> {
        if (baseline <= 0 || *target.median <= 0) return {};
        const auto value = baseline / *target.median;
        if (!std::isfinite(value) || value <= 0) return {};
        return value;
    };
    speedup = ratio(*cpu.median);
    if (!cpu_threads) return;
    summarize_times(one_worker, repetitions);
    strong_scaling_speedup = ratio(*one_worker.median);
    if (strong_scaling_speedup) parallel_efficiency = *strong_scaling_speedup / cpu_threads;
}

WorkDistribution work_distribution(const Launch& p) {
    if (!p.work_items || p.tuning.schedule != TileSchedule::legacy) return {};
    const auto& m = p.mapping;
    const auto x = distribution(m.columns, m.tile_width, p.grid.x, p.block.x);
    const auto y = distribution(m.rows, m.tile_height, p.grid.y, p.block.y);
    const auto useful = checked_product(x.assigned, y.assigned, "threads with work");
    const auto peak = checked_product(x.busiest, y.busiest, "maximum items per thread");
    if (!peak || !p.threads || useful > p.threads) throw std::logic_error("invalid work distribution");
    const auto threads = static_cast<double>(p.threads);
    const auto mean = static_cast<double>(p.work_items) / threads;
    return {useful, peak, static_cast<double>(useful) / threads, mean / static_cast<double>(peak)};
}

} // namespace stegano::execution
