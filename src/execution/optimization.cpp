#include "stegano/execution/config.hpp"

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

} // namespace

void parse_optimization(Options& pending, ExecutionConfig& config, Operation operation) {
    const auto value = [&](const char* key, const char* fallback) {
        const auto node = pending.extract(key);
        return node.empty() ? std::string(fallback) : node.mapped();
    };
    auto& m = config.memory;
    m.pinned = choice(value("--host-memory", "pageable"), "--host-memory", "pinned", "pageable");
    m.asynchronous = choice(value("--transfer-strategy", "sync"), "--transfer-strategy", "async", "sync");
    m.reuse = choice(value("--buffer-reuse", "off"), "--buffer-reuse", "on", "off");
    m.overlap = choice(value("--overlap", "off"), "--overlap", "on", "off");
    m.streams = positive(value("--streams", "1"), "--streams");
    if (pending.count("--chunk-rows")) m.chunk_rows = positive(value("--chunk-rows", ""), "--chunk-rows");
    validate_memory(m);

    // Every applicable stage sees the original global values. Leave unused
    // options in pending for the central unknown/inactive-option diagnostic.
    const Options source = pending;
    const auto stage = [&](Kernel k) {
        const std::string prefix = std::string("--") + name(k) + "-";
        const auto get = [&](const std::string& key, const char* fallback = "") {
            const auto local = prefix + key;
            const auto common = "--" + key;
            pending.erase(common);
            pending.erase(local);
            if (source.count(local)) return source.at(local);
            if (source.count(common)) return source.at(common);
            return std::string(fallback);
        };

        const auto index = static_cast<std::size_t>(k);
        auto& t = config.tuning.at(index);
        auto& geometry = config.overrides.at(index).spatial;
        const auto traversal = get("traversal", "stride");
        if (traversal == "tiled") {
            if (!geometry.value_or(config.defaults.spatial.value_or(true))) {
                throw std::invalid_argument(prefix + "traversal tiled requires 2d geometry");
            }
            geometry = true;
            t.tile_width = positive(get("tile-width"), "--tile-width");
            t.tile_height = positive(get("tile-height"), "--tile-height");
        } else if (traversal == "stride") {
            t.elements = positive(get("elements-per-thread", "1"), "--elements-per-thread");
        } else {
            throw std::invalid_argument(prefix + "traversal expects stride or tiled");
        }

        if (k == Kernel::histogram) {
            const auto memory = get("memory-strategy");
            const auto agg = get("aggregation-strategy", memory == "global" ? "global" : "block");
            if (agg == "global") t.aggregation = Aggregation::global;
            else if (agg == "warp") t.aggregation = Aggregation::warp;
            else if (agg == "block") t.aggregation = Aggregation::block;
            else if (agg == "partial") t.aggregation = Aggregation::partial;
            else throw std::invalid_argument("histogram aggregation expects global, warp, block or partial");
            const bool shared = agg == "block" || agg == "partial";
            if (!memory.empty() && memory != (shared ? "shared" : "global")) {
                throw std::invalid_argument("histogram memory strategy must match aggregation (shared or global)");
            }
            if (shared) {
                t.replicas = positive(get("partial-histograms", "1"), "--partial-histograms");
                t.padding = static_cast<unsigned>(unsigned_value(get("padding","0"), "--padding", UINT32_MAX, true));
                if (t.padding && t.replicas == 1) {
                    throw std::invalid_argument("padding requires multiple shared histogram replicas");
                }
            }
        }
        if (k == Kernel::rs || k == Kernel::fidelity) {
            const auto reduction = get("reduction-strategy", "shuffle");
            if (reduction == "shared") t.reduction = Reduction::shared;
            else if (reduction == "thread") t.reduction = Reduction::thread;
            else if (reduction == "shuffle") t.reduction = Reduction::shuffle;
            else throw std::invalid_argument(prefix + "reduction-strategy expects thread, shared or shuffle");
        }
        if (t.aggregation == Aggregation::warp || t.reduction == Reduction::shuffle) {
            t.subgroup = positive(get("subgroup-size", "32"), "--subgroup-size");
            if (t.subgroup < 2 || t.subgroup > 32 || (t.subgroup & (t.subgroup - 1))) {
                throw std::invalid_argument("--subgroup-size expects 2, 4, 8, 16 or 32");
            }
        }
        if (t.aggregation == Aggregation::block || t.aggregation == Aggregation::partial ||
            t.reduction == Reduction::shared) {
            const auto bytes = get("shared-memory-bytes");
            if (!bytes.empty()) t.requested_bytes = unsigned_value(bytes, "--shared-memory-bytes", UINT64_MAX);
        }
    };
    if (operation == Operation::analyze) {
        stage(Kernel::histogram);
        stage(Kernel::rs);
    } else {
        stage(operation == Operation::generate ? Kernel::fixture : Kernel::fidelity);
    }
}

Bands partition(std::uint64_t height, const MemoryConfig& m, unsigned copy_engines) {
    // Host-level partitioning happens before choosing CUDA blocks. A band
    // contains complete rows so even RS groups keep their original neighbours.
    validate_memory(m);
    if (m.overlap && !copy_engines) throw InvalidLaunch("overlap requires device copy engines");
    if (m.streams > height) throw InvalidLaunch("each stream needs at least one complete row");
    if (m.chunk_rows) {
        // Explicit height limit. The final band can be shorter. If there are
        // more bands than streams, execute() reuses each stream in later waves.
        const auto full = height / m.chunk_rows;
        const auto tail = height % m.chunk_rows;
        const auto count = full + (tail != 0);
        if (count < m.streams) throw InvalidLaunch("fewer chunks than streams, reduce --chunk-rows");
        if (!full) return {1, height, 1, 0};
        return {count, m.chunk_rows, full, tail};
    }
    // Otherwise distribute the rows evenly, one band per stream. Give the
    // first few streams one extra row (e.g. 11 rows over 3 -> 4, 4, 3).
    const auto small = height / m.streams;
    const auto extra = height % m.streams;
    if (!extra) return {m.streams, small, m.streams, 0};
    return {m.streams, small + 1, extra, small};
}

} // namespace stegano::execution
