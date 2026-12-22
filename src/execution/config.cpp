#include "stegano/execution/config.hpp"

#include <charconv>
#include <limits>
#include <stdexcept>
#include <utility>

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

std::string take(Options& pending, const std::string& key) {
    auto node = pending.extract(key);
    return node.empty() ? std::string{} : std::move(node.mapped());
}

std::optional<BlockChoice> parse_block(Options& pending, const std::string& prefix) {
    // A block can be specified in three ways. Convert a warp count into threads only once the
    // device's warp size is known.
    const auto block = take(pending, prefix + "block-dim");
    const auto threads = take(pending, prefix + "threads-per-block");
    const auto warps = take(pending, prefix + "warps-per-block");
    if ((!block.empty() + !threads.empty() + !warps.empty()) > 1) {
        throw std::invalid_argument(prefix + "block-dim, threads-per-block and warps-per-block conflict");
    }
    if (!block.empty()) {
        return BlockChoice{shape(block, prefix + "block-dim", false), 0};
    }
    if (!threads.empty()) {
        return BlockChoice{{component(threads, prefix + "threads-per-block")}, 0};
    }
    if (!warps.empty()) {
        return BlockChoice{{}, component(warps, prefix + "warps-per-block")};
    }
    return std::nullopt;
}

std::optional<GridChoice> parse_grid(Options& pending, const std::string& prefix) {
    // An explicit grid fixes the block count. An automatic axis or a limit gives the planner
    // some discretion. The Colab form omits --num-blocks when BLOCKS=0.
    const auto mode = take(pending, prefix + "grid-mode");
    const auto grid = take(pending, prefix + "grid-dim");
    const auto blocks = take(pending, prefix + "num-blocks");
    const auto limit = take(pending, prefix + "grid-limit");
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
        return choice;
    }
    return std::nullopt;
}

// Consume complete choices at each scope. An override replaces the entire
// grid (including mode), or the entire block, never an individual axis.
KernelConfig scope(Options& pending, const std::string& prefix) {
    KernelConfig config;
    const auto geometry = take(pending, prefix + "geometry");
    if (!geometry.empty()) {
        if (geometry != "1d" && geometry != "2d") {
            throw std::invalid_argument(prefix + "geometry expects 1d or 2d");
        }
        config.spatial = geometry == "2d";
    }

    config.block = parse_block(pending, prefix);
    config.grid = parse_grid(pending, prefix);
    return config;
}

// The merge is conditional on histogram tuning and has a separate 1D grid.
std::vector<Kernel> primary_kernels(Operation operation) {
    switch (operation) {
        case Operation::analyze: return {Kernel::histogram, Kernel::rs};
        case Operation::generate: return {Kernel::fixture};
        case Operation::verify: return {Kernel::fidelity};
    }
    throw std::invalid_argument("unknown operation");
}

} // namespace

// Validate the inherited shapes even if a device later replaces a whole
// block/grid. A conflicting pair of aliases at one scope is still an error.
void validate_batch_shapes(Options options) {
    for (const auto* prefix : {"--", "--histogram-", "--rs-", "--merge-"}) {
        scope(options, prefix);
    }
}

void parse_optimization(const Options& source, Options& pending, ExecutionConfig& config,
                        const std::vector<Kernel>& kernels);

ExecutionConfig parse_config(const Options& options, Operation operation) {
    // Each parser removes only supported arguments from pending. Any remaining entry indicates
    // an incompatible combination or misspelled flag. Report it before computation starts.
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
    if (config.backend == "cpu-threaded") {
        auto& cpu = config.cpu;
        if (auto t = take(pending, "--cpu-threads"); !t.empty())
            cpu.threads = static_cast<unsigned>(unsigned_value(t, "--cpu-threads", CpuConfig::max_threads));
        if (auto c = take(pending, "--chunk-size"); !c.empty())
            cpu.chunk_size = static_cast<std::size_t>(unsigned_value(c, "--chunk-size", SIZE_MAX));
        if (auto policy = take(pending, "--schedule"); !policy.empty()) {
            if (policy != "static" && policy != "dynamic")
                throw std::invalid_argument("cpu-threaded --schedule expects static or dynamic");
            cpu.dynamic = policy == "dynamic";
        }
        if (!pending.empty()) throw std::invalid_argument(pending.begin()->first + " is unsupported on cpu-threaded");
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
    const auto kernels = primary_kernels(operation);
    for (auto k : kernels) {
        config.overrides_for(k) = scope(pending, std::string("--") + name(k) + "-");
    }
    if (config.backend == "cuda-optimized") {
        parse_optimization(options, pending, config, kernels);
        if (operation == Operation::analyze &&
            config.tuning_for(Kernel::histogram).aggregation == Aggregation::partial) {
            auto& merge = config.overrides_for(Kernel::merge);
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
