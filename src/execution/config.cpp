#include "stegano/execution/config.hpp"

#include <charconv>
#include <limits>
#include <stdexcept>

namespace stegano::execution {

const char* name(Kernel kernel) {
    switch (kernel) {
        case Kernel::histogram: return "histogram";
        case Kernel::rs: return "rs";
        case Kernel::fixture: return "fixture";
        case Kernel::fidelity: return "fidelity";
        case Kernel::merge: return "merge";
    }
    throw std::logic_error("unknown kernel");
}

const char* name(GridMode mode) {
    switch (mode) {
        case GridMode::automatic: return "auto";
        case GridMode::manual: return "manual";
        case GridMode::hybrid: return "hybrid";
    }
    throw std::logic_error("unknown grid mode");
}

std::uint64_t unsigned_value(std::string_view text, std::string_view option, std::uint64_t max,
                             bool zero_allowed) {
    std::uint64_t n{};
    if (!text.empty()) {
        const auto end = text.data() + text.size();
        const auto r = std::from_chars(text.data(), end, n);
        if (r.ec == std::errc{} && r.ptr == end && n <= max && (zero_allowed || n != 0)) {
            return n;
        }
    }
    throw std::invalid_argument(std::string(option) + " expects an integer from " +
                                (zero_allowed ? "0" : "1") + " to " + std::to_string(max) +
                                ", got '" + std::string(text) + "'");
}

namespace {

std::uint32_t component(std::string_view text, const std::string& flag) {
    return static_cast<std::uint32_t>(unsigned_value(text, flag, UINT32_MAX));
}

Shape shape(std::string_view text, const std::string& flag, bool grid) {
    std::array<std::uint32_t, 3> dims{1, 1, 1};
    std::size_t count = 0;
    for (;;) {
        if (count == dims.size()) {
            throw std::invalid_argument(flag + " accepts at most three axes");
        }
        const auto comma = text.find(',');
        const auto field = text.substr(0, comma);
        dims[count++] = grid && field == "auto" ? 0 : component(field, flag);
        if (comma == text.npos) {
            break;
        }
        text.remove_prefix(comma + 1);
    }
    if (dims[2] != 1) {
        throw std::invalid_argument(flag + " requires Z=1 for grayscale matrices");
    }
    if ((dims[0] == 0 || dims[1] == 0) && (count < 2 || dims[0] == dims[1])) {
        throw std::invalid_argument(flag + " needs X,auto or auto,Y for a hybrid grid");
    }
    return {dims[0], dims[1], dims[2]};
}

// Consume complete choices at each scope. An override replaces the entire
// grid (including mode), or the entire block, never an individual axis.
KernelConfig scope(Options& pending, const std::string& prefix) {
    const auto take = [&](const char* field) {
        const auto node = pending.extract(prefix + field);
        return node.empty() ? std::string{} : node.mapped();
    };
    KernelConfig config;
    const auto geometry = take("geometry");
    if (!geometry.empty()) {
        if (geometry != "1d" && geometry != "2d") {
            throw std::invalid_argument(prefix + "geometry expects 1d or 2d");
        }
        config.spatial = geometry == "2d";
    }

    const auto block = take("block-dim");
    const auto threads = take("threads-per-block");
    const auto warps = take("warps-per-block");
    if ((!block.empty() + !threads.empty() + !warps.empty()) > 1) {
        throw std::invalid_argument(prefix + "block-dim, threads-per-block and warps-per-block conflict");
    }
    if (!block.empty()) {
        config.block = BlockChoice{shape(block, prefix + "block-dim", false), 0};
    } else if (!threads.empty()) {
        config.block = BlockChoice{{component(threads, prefix + "threads-per-block")}, 0};
    } else if (!warps.empty()) {
        config.block = BlockChoice{{}, component(warps, prefix + "warps-per-block")};
    }

    const auto mode = take("grid-mode");
    const auto grid = take("grid-dim");
    const auto blocks = take("num-blocks");
    const auto limit = take("grid-limit");
    if ((!grid.empty() + !blocks.empty() + !limit.empty()) > 1) {
        throw std::invalid_argument(prefix + "grid-dim, num-blocks and grid-limit conflict");
    }
    GridChoice choice;
    if (!grid.empty()) {
        choice.dimensions = shape(grid, prefix + "grid-dim", true);
        choice.mode = choice.dimensions.x && choice.dimensions.y ? GridMode::manual : GridMode::hybrid;
    } else if (!blocks.empty()) {
        choice.mode = GridMode::manual;
        choice.dimensions = {component(blocks, prefix + "num-blocks")};
    } else if (!limit.empty()) {
        choice.mode = GridMode::hybrid;
        choice.limit = component(limit, prefix + "grid-limit");
    }
    if (!mode.empty() && mode != name(choice.mode)) {
        throw std::invalid_argument(prefix + "grid-mode " + mode + " conflicts with grid arguments. "
            "Use auto alone, manual with a grid, or hybrid with a limit or mixed axes");
    }
    if (!mode.empty() || choice.mode != GridMode::automatic) {
        config.grid = choice;
    }
    return config;
}

bool active(Kernel kernel, Operation op) {
    if (kernel == Kernel::fixture) return op == Operation::generate;
    if (kernel == Kernel::fidelity) return op == Operation::verify;
    return op == Operation::analyze;
}

} // namespace

void parse_optimization(Options& pending, ExecutionConfig& config, Operation operation);

ExecutionConfig parse_config(const Options& options, Operation operation) {
    ExecutionConfig config;
    auto pending = options;
    for (const auto& entry : options) {
        if (entry.second.empty()) throw std::invalid_argument("missing value for " + entry.first);
    }
    if (auto key = pending.extract("--backend"); !key.empty()) {
        config.backend = key.mapped();
    }
    if (config.backend == "cpu" || config.backend == "cpu-serial") {
        if (!pending.empty()) {
            throw std::invalid_argument(pending.begin()->first + " is unsupported on serial CPU");
        }
        return config;
    }
    if (config.backend != "cuda-naive" && config.backend != "cuda-optimized") {
        throw std::invalid_argument("unsupported backend: " + config.backend);
    }
    if (auto key = pending.extract("--device"); !key.empty()) {
        config.device = static_cast<int>(unsigned_value(key.mapped(), "--device",
                                         std::numeric_limits<int>::max(), true));
    }
    // Parse the common launch policy once, then the active per-kernel
    // overrides (e.g. --rs-block-dim). resolve() later checks device limits.
    config.defaults = scope(pending, "--");
    for (auto k : {Kernel::histogram, Kernel::rs, Kernel::fixture, Kernel::fidelity}) {
        if (active(k, operation)) {
            config.overrides[static_cast<std::size_t>(k)] =
                scope(pending, std::string("--") + name(k) + "-");
        }
    }
    if (config.backend == "cuda-optimized") {
        parse_optimization(pending, config, operation);
        if (operation == Operation::analyze &&
            config.tuning.at(static_cast<std::size_t>(Kernel::histogram)).aggregation == Aggregation::partial) {
            auto& merge = config.overrides.at(static_cast<std::size_t>(Kernel::merge));
            merge = scope(pending, "--merge-");
            if (merge.spatial.value_or(false)) {
                throw std::invalid_argument("the histogram merge uses 1d bin indices");
            }
        }
    }
    if (!pending.empty()) {
        throw std::invalid_argument("unknown option or inactive kernel: " + pending.begin()->first);
    }
    return config;
}

} // namespace stegano::execution
