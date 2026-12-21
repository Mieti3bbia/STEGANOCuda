#include "stegano/execution/config.hpp"

#include <utility>

namespace stegano::execution {

const char* name(Aggregation strategy) {
    switch (strategy) {
        case Aggregation::none: return "none";
        case Aggregation::global: return "global";
        case Aggregation::warp: return "warp";
        case Aggregation::block: return "block";
        case Aggregation::partial: return "partial";
    }
    throw std::logic_error("unknown aggregation strategy");
}

const char* name(Reduction strategy) {
    switch (strategy) {
        case Reduction::none: return "none";
        case Reduction::thread: return "thread";
        case Reduction::shared: return "shared";
        case Reduction::shuffle: return "shuffle";
    }
    throw std::logic_error("unknown reduction strategy");
}

namespace {

unsigned positive(const std::string& value, const char* key) {
    return static_cast<unsigned>(unsigned_value(value, key, UINT32_MAX));
}

bool choice(const std::string& text, const char* flag, const char* yes, const char* no) {
    if (text == yes) return true;
    if (text == no) return false;
    throw std::invalid_argument(std::string(flag) + " expects " + yes + " or " + no);
}

void validate_memory(const MemoryConfig& m) {
    if (!m.streams || m.streams > 32) {
        throw std::invalid_argument("--streams expects 1..32 workspace slots");
    }
    if (m.asynchronous && !m.pinned) {
        throw std::invalid_argument("async transfers require --host-memory pinned");
    }
    if (m.streams > 1 && !m.asynchronous) {
        throw std::invalid_argument("multiple streams require --transfer-strategy async");
    }
    if (m.overlap && m.streams < 2) {
        throw std::invalid_argument("--overlap on requires at least two streams");
    }
}

MemoryConfig parse_memory(Options& pending) {
    const auto value = [&](const char* key, const char* fallback) {
        auto node = pending.extract(key);
        return node.empty() ? std::string(fallback) : std::move(node.mapped());
    };
    MemoryConfig m;
    m.pinned = choice(value("--host-memory", "pageable"), "--host-memory", "pinned", "pageable");
    m.asynchronous = choice(value("--transfer-strategy", "sync"), "--transfer-strategy", "async", "sync");
    m.reuse = choice(value("--buffer-reuse", "off"), "--buffer-reuse", "on", "off");
    m.overlap = choice(value("--overlap", "off"), "--overlap", "on", "off");
    m.streams = positive(value("--streams", "1"), "--streams");
    if (pending.count("--chunk-rows")) m.chunk_rows = positive(value("--chunk-rows", ""), "--chunk-rows");
    validate_memory(m);
    return m;
}

// The same global flag can target both histogram and RS. Read from the
// original request even after another kernel has consumed the shared key.
// Only remove applicable options so inactive flags still produce an error.
struct KernelOptions {
    const Options& source;
    Options& pending;
    std::string prefix;

    std::string get(const std::string& field, const char* fallback = "") const {
        const auto local = prefix + field;
        const auto common = "--" + field;
        pending.erase(common);
        pending.erase(local);
        if (const auto it = source.find(local); it != source.end()) return it->second;
        if (const auto it = source.find(common); it != source.end()) return it->second;
        return fallback;
    }
};

void parse_traversal(const KernelOptions& opts, Optimization& t, std::optional<bool>& spatial,
                     std::optional<bool> default_spatial) {
    const auto traversal = opts.get("traversal", "stride");
    if (traversal == "stride") {
        t.elements = positive(opts.get("elements-per-thread", "1"), "--elements-per-thread");
        return;
    }
    if (traversal != "tiled") {
        throw std::invalid_argument(opts.prefix + "traversal expects stride or tiled");
    }
    if (!spatial.value_or(default_spatial.value_or(true))) {
        throw std::invalid_argument(opts.prefix + "traversal tiled requires 2d geometry");
    }
    spatial = true;
    t.tile_width = positive(opts.get("tile-width"), "--tile-width");
    t.tile_height = positive(opts.get("tile-height"), "--tile-height");
}

void parse_histogram(const KernelOptions& opts, Optimization& t) {
    const auto memory = opts.get("memory-strategy");
    const auto agg = opts.get("aggregation-strategy", memory == "global" ? "global" : "block");
    if (agg == "global") t.aggregation = Aggregation::global;
    else if (agg == "warp") t.aggregation = Aggregation::warp;
    else if (agg == "block") t.aggregation = Aggregation::block;
    else if (agg == "partial") t.aggregation = Aggregation::partial;
    else throw std::invalid_argument("histogram aggregation expects global, warp, block or partial");

    if (!memory.empty() && memory != (t.shared_histogram() ? "shared" : "global")) {
        throw std::invalid_argument("histogram memory strategy must match aggregation (shared or global)");
    }
    if (!t.shared_histogram()) return;

    t.replicas = positive(opts.get("partial-histograms", "1"), "--partial-histograms");
    t.padding = static_cast<unsigned>(unsigned_value(opts.get("padding", "0"), "--padding", UINT32_MAX, true));
    if (t.padding && t.replicas == 1) {
        throw std::invalid_argument("padding requires multiple shared histogram replicas");
    }
}

Reduction parse_reduction(const KernelOptions& opts) {
    const auto reduction = opts.get("reduction-strategy", "shuffle");
    if (reduction == "shared") return Reduction::shared;
    if (reduction == "thread") return Reduction::thread;
    if (reduction == "shuffle") return Reduction::shuffle;
    throw std::invalid_argument(opts.prefix + "reduction-strategy expects thread, shared or shuffle");
}

void parse_resources(const KernelOptions& opts, Optimization& t) {
    if (t.uses_subgroups()) {
        t.subgroup = positive(opts.get("subgroup-size", "32"), "--subgroup-size");
        if (!t.valid_subgroup()) {
            throw std::invalid_argument("--subgroup-size expects 2, 4, 8, 16 or 32");
        }
    }
    if (t.shared_histogram() || t.reduction == Reduction::shared) {
        const auto bytes = opts.get("shared-memory-bytes");
        if (!bytes.empty()) t.requested_bytes = unsigned_value(bytes, "--shared-memory-bytes", UINT64_MAX);
    }
}

// M08B · La stessa politica si applica ai due kernel di analyze.
// Manteniamo fissi il trasferimento e l'aggregazione dell'istogramma
// così il confronto riguarda la distribuzione delle tile tra i blocchi.
void parse_tile_schedule(Options& pending, ExecutionConfig& config, const std::vector<Kernel>& kernels) {
    const auto policy = pending.extract("--tile-schedule").mapped();
    TileSchedule schedule;
    if (policy == "per-tile") schedule = TileSchedule::per_tile;
    else if (policy == "contiguous") schedule = TileSchedule::contiguous;
    else if (policy == "cyclic") schedule = TileSchedule::cyclic;
    else if (policy == "dynamic") schedule = TileSchedule::dynamic;
    else throw std::invalid_argument("--tile-schedule expects per-tile, contiguous, cyclic or dynamic");
    const auto& m = config.memory;
    if (m.streams != 1 || m.chunk_rows || m.pinned || m.asynchronous ||
        config.tuning_for(Kernel::histogram).aggregation != Aggregation::block) {
        throw std::invalid_argument("tile scheduling requires block aggregation and one synchronous pageable image");
    }
    unsigned chunk = 1;
    if (pending.count("--tiles-per-claim")) {
        if (schedule != TileSchedule::dynamic) throw std::invalid_argument("--tiles-per-claim requires dynamic scheduling");
        chunk = positive(pending.extract("--tiles-per-claim").mapped(), "--tiles-per-claim");
    }
    const bool trace = pending.count("--trace-assignments") &&
        choice(pending.extract("--trace-assignments").mapped(), "--trace-assignments", "on", "off");
    for (auto k : kernels) {
        auto& t = config.tuning_for(k);
        if (!t.tile_width) throw std::invalid_argument("--tile-schedule requires --traversal tiled for both kernels");
        const auto& local = config.overrides_for(k);
        // per-tile ricava il numero di blocchi dalle tile del singolo kernel. Con i blocchi
        // persistenti scegliamo esplicitamente la griglia. Un blocco può quindi elaborare più
        // tile o esaurire la coda prima di ricevere lavoro.
        const auto mode = local.grid.value_or(config.defaults.grid.value_or(GridChoice{})).mode;
        if (mode != (schedule == TileSchedule::per_tile ? GridMode::automatic : GridMode::manual))
            throw std::invalid_argument("per-tile requires auto grid, persistent schedules require --num-blocks or --grid-dim");
        t.schedule = schedule;
        t.tiles_per_claim = chunk;
        t.trace_assignments = trace;
    }
}

} // namespace

void parse_optimization(const Options& source, Options& pending, ExecutionConfig& config,
                        const std::vector<Kernel>& kernels) {
    config.memory = parse_memory(pending);
    for (auto k : kernels) {
        const KernelOptions opts{source, pending, std::string("--") + name(k) + "-"};
        auto& t = config.tuning_for(k);
        parse_traversal(opts, t, config.overrides_for(k).spatial, config.defaults.spatial);
        if (k == Kernel::histogram) parse_histogram(opts, t);
        if (k == Kernel::rs || k == Kernel::fidelity) t.reduction = parse_reduction(opts);
        parse_resources(opts, t);
    }
    if (kernels.front() != Kernel::histogram || !pending.count("--tile-schedule")) return;
    parse_tile_schedule(pending, config, kernels);
}

Bands partition(std::uint64_t height, const MemoryConfig& m, unsigned copy_engines) {
    // La CPU suddivide l'immagine in fasce prima di scegliere i blocchi CUDA. Le righe
    // rimangono intere, così i gruppi RS mantengono i propri vicini.
    validate_memory(m);
    if (m.overlap && !copy_engines) throw InvalidLaunch("overlap requires device copy engines");
    if (m.streams > height) throw InvalidLaunch("each stream needs at least one complete row");
    if (m.chunk_rows) {
        // Con --chunk-rows si imposta l'altezza massima. Per 11 righe e fasce da 4 si ottiene
        // 4, 4, 3. Con due stream la terza fascia riusa uno slot dopo il completamento delle
        // prime due.
        const auto full = height / m.chunk_rows;
        const auto tail = height % m.chunk_rows;
        const auto count = full + (tail != 0);
        if (count < m.streams) throw InvalidLaunch("fewer chunks than streams, reduce --chunk-rows");
        if (!full) return {1, height, 1, 0};
        return {count, m.chunk_rows, full, tail};
    }
    // Senza limite esplicito distribuiamo uniformemente le righe, una fascia per stream. Le
    // prime ricevono una riga extra quando la divisione ha resto.
    const auto small = height / m.streams;
    const auto extra = height % m.streams;
    if (!extra) return {m.streams, small, m.streams, 0};
    return {m.streams, small + 1, extra, small};
}

} // namespace stegano::execution
