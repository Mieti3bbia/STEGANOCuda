#include "options.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace stegano::cli {

std::string_view usage() {
    return
        "Usage:\n"
        "  steganocuda info --input FILE\n"
        "  steganocuda copy --input FILE --output NEW_FILE\n"
        "  steganocuda analyze (--input FILE | --synthetic KIND --width W --height H)\n"
        "                      [--seed UINT32 | --intensity BYTE] [--output NEW_FILE]\n"
        "  steganocuda generate --input COVER --output NEW_PGM --manifest NEW_JSON\n"
        "                       --rate BPP --seed UINT32\n"
        "  steganocuda verify --cover COVER --input TEST --manifest JSON [--output NEW_FILE]\n"
        "Compute options: [--format text|json] [--execution-output NEW_JSON]\n"
        "  [--warmup 1..100] [--repetitions 10..1000] for CPU and selected backend.\n"
        "  --execution-output enables timing (1 warmup, 10 measured by default).\n"
        "  Use --repetitions 1 for single-call diagnostics without speedup.\n"
        "  [--backend cpu|cpu-serial"
#ifdef STEGANO_CUDA
        "|cuda-naive|cuda-optimized]\n"
        "CUDA: [--device ID] [--geometry 1d|2d] [--grid-mode auto|manual|hybrid]\n"
        "  [--threads-per-block T | --warps-per-block P | --block-dim X[,Y[,1]]]\n"
        "  [--num-blocks G | --grid-dim X[,Y[,1]] | --grid-limit L]\n"
        "  Hybrid uses a 1D limit or one auto axis in 2D. Prefix launch options with\n"
        "  histogram-, rs-, fixture- or fidelity- for kernel-specific overrides.\n"
        "CUDA optimized only (merge- sets separate 1D partial histogram merge geometry):\n"
        "  [--traversal stride --elements-per-thread E | --traversal tiled --tile-width W --tile-height H]\n"
        "  Histogram: [--aggregation-strategy global|warp|block|partial] [--memory-strategy global|shared]\n"
        "  Shared histogram: [--partial-histograms P] [--padding N]\n"
        "  RS and fidelity: [--reduction-strategy thread|shared|shuffle]\n"
        "  [--subgroup-size 2|4|8|16|32] [--shared-memory-bytes N]\n"
        "  [--host-memory pageable|pinned] [--transfer-strategy sync|async] [--buffer-reuse on|off]\n"
        "  [--streams 1..32] [--chunk-rows R] [--overlap on|off]. Async requires pinned memory.\n"
#else
        "] (CPU-only build)\n"
#endif
        "Synthetic: uniform, binary and skewed require --seed. Constant accepts\n"
        "  --intensity 0..255. Gradient and checkerboard need no further options.\n"
        "\nRead one binary PGM (P5, maxval 255). Copy preserves all pixels and\n"
        "writes a canonical header. Existing files are never overwritten.\n"
        "Analysis and verification default to text on stdout or JSON with --output.\n"
        "Generation uses only synthetic test bits at rates from 0 to 1 bit/pixel.\n";
}

namespace {

using execution::Operation;
using execution::unsigned_value;

std::optional<Operation> operation_for(std::string_view command) {
    if (command == "analyze") return Operation::analyze;
    if (command == "generate") return Operation::generate;
    if (command == "verify") return Operation::verify;
    if (command == "info" || command == "copy") return std::nullopt;
    throw std::invalid_argument("unknown command");
}

execution::Options read_flags(int argc, char** argv) {
    execution::Options options;
    for (int i = 2; i < argc; i += 2) {
        const std::string option = argv[i];
        if (option.compare(0, 2, "--") != 0 || i + 1 == argc || argv[i + 1][0] == '\0' ||
            std::string_view(argv[i + 1]).substr(0, 2) == "--") {
            throw std::invalid_argument("expected an option and value at " + option);
        }
        if (!options.emplace(option, argv[i + 1]).second) {
            throw std::invalid_argument("duplicate option " + option);
        }
    }
    return options;
}

std::string take(execution::Options& flags, const char* key, bool required = false) {
    auto node = flags.extract(key);
    if (!node.empty()) return std::move(node.mapped());
    if (required) throw std::invalid_argument(std::string("missing ") + key);
    return {};
}

domain::MatrixConfig parse_matrix(execution::Options& flags) {
    if (flags.count("--input")) throw std::invalid_argument("select one image source");
    domain::MatrixConfig matrix;
    matrix.distribution = take(flags, "--synthetic");
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    matrix.width = static_cast<std::size_t>(unsigned_value(take(flags, "--width", true), "--width", max));
    matrix.height = static_cast<std::size_t>(unsigned_value(take(flags, "--height", true), "--height", max));
    if (flags.count("--seed")) {
        matrix.seed = static_cast<std::uint32_t>(unsigned_value(take(flags, "--seed"), "--seed", UINT32_MAX, true));
    }
    if (flags.count("--intensity")) {
        matrix.intensity = static_cast<std::uint8_t>(
            unsigned_value(take(flags, "--intensity"), "--intensity", 255, true));
    }
    return matrix;
}

io::ReportFormat parse_format(const std::string& value, bool report_to_file) {
    if (value.empty()) return report_to_file ? io::ReportFormat::json : io::ReportFormat::text;
    if (value == "json") return io::ReportFormat::json;
    if (value == "text") return io::ReportFormat::text;
    throw std::invalid_argument("select text or json for --format");
}

// No timing request and an explicit single run both bypass the measurement
// loop. Only the latter may have an execution record with performance: null.
std::optional<execution::Performance> parse_timing(execution::Options& flags, const Options& opts) {
    const auto repetitions = take(flags, "--repetitions");
    const auto warmup = take(flags, "--warmup");
    if (opts.execution_output.empty() && repetitions.empty() && warmup.empty()) return std::nullopt;

    execution::Performance policy;
    if (!repetitions.empty()) {
        policy.repetitions = static_cast<unsigned>(unsigned_value(repetitions, "--repetitions", 1000));
    }
    if (policy.repetitions == 1) {
        if (!warmup.empty()) throw std::invalid_argument("single run excludes --warmup");
        return std::nullopt;
    }
    if (!warmup.empty()) policy.warmup = static_cast<unsigned>(unsigned_value(warmup, "--warmup", 100));
    policy.validate();
    if (opts.format == io::ReportFormat::json && opts.execution_output.empty()) {
        throw std::invalid_argument("use --execution-output NEW_JSON for timings with JSON results");
    }
    return policy;
}

} // namespace

Options parse(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument("missing command");
    Options opts;
    opts.command = argv[1];
    const auto operation = operation_for(opts.command);
    opts.requested = read_flags(argc, argv);
    // Keep requested intact for the report. Only backend flags should reach parse_config.
    auto flags = opts.requested;
    if (operation == Operation::analyze && flags.count("--synthetic")) {
        opts.matrix = parse_matrix(flags);
        opts.input = "synthetic-" + opts.matrix->distribution;
    } else {
        opts.input = take(flags, "--input", true);
    }
    const bool generate = operation == Operation::generate;
    if (opts.command != "info") opts.output = take(flags, "--output", generate || opts.command == "copy");
    if (!operation) {
        if (!flags.empty()) throw std::invalid_argument("unsupported option " + flags.begin()->first);
        return opts;
    }

    if (generate || operation == Operation::verify) opts.manifest = take(flags, "--manifest", true);
    if (generate) {
        opts.trial = domain::FixtureConfig::parse(take(flags, "--rate", true), take(flags, "--seed", true));
    }
    if (operation == Operation::verify) opts.cover = take(flags, "--cover", true);

    // In generate, --output is a PGM. Its report still goes to stdout.
    opts.execution_output = take(flags, "--execution-output");
    opts.format = parse_format(take(flags, "--format"), !generate && !opts.output.empty());
    opts.performance = parse_timing(flags, opts);
    opts.execution = execution::parse_config(flags, *operation);
    return opts;
}

} // namespace stegano::cli
