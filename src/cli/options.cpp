#include "options.hpp"
#include "stegano/compute/compute_backend.hpp"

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
        "                      [--format json-inline] for one analysis and launch details on stdout\n"
        "                      (excludes output files, warmup and repetitions)\n"
        "  steganocuda generate --input COVER --output NEW_PGM --manifest NEW_JSON\n"
        "                       --rate BPP --seed UINT32\n"
        "  steganocuda verify --cover COVER --input TEST --manifest JSON [--output NEW_FILE]\n"
        "  steganocuda batch (--input-dir DIR | --input-list FILE | --synthetic KIND --width W --height H\n"
        "                    --matrix-count N [--seed UINT32 | --intensity BYTE]) [--batch-size N]\n"
        "                    [--backend NAME] [--schedule POLICY] [--output NEW_FILE]\n"
        "  Serial/CUDA batch: --schedule contiguous|round-robin\n"
        "  cpu-threaded: [--cpu-threads 1..256] [--schedule static|dynamic] [--chunk-size N]\n"
        "  Defaults: 2 workers, static, 4096 pixels or RS groups, 1 image for batch.\n"
        "  Batch writes consolidated JSON by default. A list uses one PGM path per line.\n"
        "  steganocuda benchmark --config FILE --output NEW_DIR [--algorithm analyze|generate|verify|batch]\n"
        "                       [--max-cases N] [--max-seconds S] [--max-bytes N] [case overrides]\n"
        "  steganocuda benchmark --replay DIR/report.json --output NEW_DIR\n"
        "  Keep config.json beside report.json. Replay restores the original overrides and budgets.\n"
        "  Both forms accept --source-sha256 HEX [--source-dirty true|false] for the current snapshot.\n"
#ifdef STEGANO_CUDA
        "  CUDA batch: [--devices ID[,ID...]] [--gpu-count N] [--images-per-device N[,N...]]\n"
        "  Device overrides use --device-ID-option, e.g. --device-1-rs-block-dim 8,4.\n"
        "  cuda-optimized batch also supports --transfer-strategy batched (one stream).\n"
#endif
        "  Benchmark requires Python 3.9+, 1..100 warmups and 10..1000 repetitions.\n"
        "  The following execution-output and diagnostic options apply to single-image commands.\n"
        "Compute options: [--format text|json] [--execution-output NEW_JSON]\n"
        "  [--warmup 1..100] [--repetitions 10..1000] for CPU and selected backend.\n"
        "  --execution-output enables timing (1 warmup, 10 measured by default).\n"
        "  Use --repetitions 1 for single-call diagnostics without speedup.\n"
        "  [--backend cpu|cpu-serial|cpu-threaded"
#ifdef STEGANO_CUDA
        "|cuda-naive|cuda-optimized]\n"
        "CUDA: [--device ID] [--geometry 1d|2d] [--grid-mode auto|manual|hybrid]\n"
        "  [--threads-per-block T | --warps-per-block P | --block-dim X[,Y[,1]]]\n"
        "  [--num-blocks G | --grid-dim X[,Y[,1]] | --grid-limit L]\n"
        "  Hybrid uses a 1D limit or one auto axis in 2D. Prefix launch options with\n"
        "  histogram-, rs-, fixture- or fidelity- for kernel-specific overrides.\n"
        "CUDA optimized only (merge- sets separate 1D partial histogram merge geometry):\n"
        "  [--traversal stride --elements-per-thread E | --traversal tiled --tile-width W --tile-height H]\n"
        "  Tiled analyze: --tile-schedule per-tile|contiguous|cyclic|dynamic [--trace-assignments on|off]\n"
        "  Use auto grid for per-tile, --num-blocks N otherwise. Dynamic takes --tiles-per-claim K.\n"
        "  Histogram: [--aggregation-strategy global|warp|block|partial] [--memory-strategy global|shared]\n"
        "  Shared histogram: [--partial-histograms P] [--padding N]\n"
        "  RS and fidelity: [--reduction-strategy thread|shared|shuffle]\n"
        "  [--subgroup-size 2|4|8|16|32] [--shared-memory-bytes N]\n"
        "  [--host-memory pageable|pinned] [--transfer-strategy sync|async] [--buffer-reuse on|off]\n"
        "  [--streams 1..32] [--chunk-rows R] [--overlap on|off]. Async requires pinned memory.\n"
#else
        "] (CPU-only build)\n"
#endif
        "Synthetic: uniform, binary, skewed and mixed require --seed. Constant accepts\n"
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
    if (command == "info" || command == "copy" || command == "batch") return std::nullopt;
    throw std::invalid_argument("unknown command");
}

} // namespace

execution::Options read_flags(int argc, char** argv) {
    // The notebook passes an argument list directly without a shell. Each option has one value,
    // including shapes such as "32,8". Reject ambiguous duplicate keys before creating a backend
    // or opening an image.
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

std::string take(execution::Options& flags, const char* key, bool required) {
    auto node = flags.extract(key);
    if (!node.empty()) return std::move(node.mapped());
    if (required) throw std::invalid_argument(std::string("missing ") + key);
    return {};
}

namespace {

domain::MatrixConfig parse_matrix(execution::Options& flags) {
    // A PGM supplies its dimensions in the header. Only the synthetic generator needs width,
    // height and distribution parameters from the CLI.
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

void parse_batch(execution::Options& flags, Options& opts, std::size_t job_limit) {
    // Each job represents an entire image. The batch plan assigns jobs to workers. The launch
    // plan distributes pixels within one image.
    using application::ImageJob;
    const auto directory = take(flags, "--input-dir");
    const auto list = take(flags, "--input-list");
    const bool synthetic = flags.count("--synthetic") != 0;
    if ((!directory.empty() + !list.empty() + synthetic) != 1) {
        throw std::invalid_argument("batch requires exactly one of --input-dir, --input-list or --synthetic");
    }
    const auto count = take(flags, "--matrix-count", synthetic);
    const auto n = count.empty() ? 0 : static_cast<std::size_t>(unsigned_value(count, "--matrix-count", SIZE_MAX));
    if (n > job_limit) throw std::length_error("batch exceeds benchmark job budget");
    if (synthetic) {
        opts.jobs = ImageJob::synthetic(parse_matrix(flags), n);
    } else {
        opts.jobs = ImageJob::files(directory.empty() ? list : directory, !directory.empty(), job_limit);
        if (n && n != opts.jobs.size()) throw std::invalid_argument("--matrix-count disagrees with input collection");
    }
    opts.output = take(flags, "--output");
    opts.format = parse_format(take(flags, "--format"), true);
    std::vector<execution::DeviceIdentity> devices;
    if (const auto it = flags.find("--backend"); it != flags.end() &&
        (it->second == "cuda-naive" || it->second == "cuda-optimized")) {
        devices = compute::visible_devices();
    }
    opts.batch = execution::plan_batch(std::move(flags), opts.jobs.size(), devices);
}

// A sweep must supply both counts. Only a direct CLI call may request one
// diagnostic launch, with no warmup or statistical summary.
execution::Performance read_timing(execution::Options& flags, bool sweep) {
    execution::Performance policy;
    const auto repetitions = take(flags, "--repetitions", sweep);
    if (!repetitions.empty()) {
        policy.repetitions = static_cast<unsigned>(unsigned_value(repetitions, "--repetitions", 1000));
    }
    const auto warmup = take(flags, "--warmup", sweep);
    if (!sweep && policy.repetitions == 1) {
        if (!warmup.empty()) throw std::invalid_argument("single run excludes --warmup");
        return policy;
    }
    if (!warmup.empty()) policy.warmup = static_cast<unsigned>(unsigned_value(warmup, "--warmup", 100));
    policy.validate();
    return policy;
}

std::optional<execution::Performance> parse_timing(execution::Options& flags, const Options& opts) {
    // Without timing options the service takes the single-call path. Requesting the diagnostic
    // file alone enables the default repetitions.
    if (opts.execution_output.empty() && !flags.count("--repetitions") && !flags.count("--warmup"))
        return std::nullopt;
    const auto policy = read_timing(flags, false);
    if (policy.repetitions == 1) return std::nullopt;
    if (opts.format == io::ReportFormat::json && opts.execution_output.empty()) {
        throw std::invalid_argument("use --execution-output NEW_JSON for timings with JSON results");
    }
    return policy;
}

} // namespace

execution::Performance benchmark_timing(execution::Options& flags) {
    return read_timing(flags, true);
}

Options parse(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument("missing command");
    return parse_workload(argv[1], read_flags(argc, argv));
}

Options parse_workload(std::string_view command, execution::Options request,
                       std::optional<std::size_t> benchmark_job_limit) {
    Options opts;
    opts.command = command;
    const auto operation = operation_for(opts.command);
    opts.requested = std::move(request);
    // Keep requested intact for the report. Only backend flags should reach parse_config.
    auto flags = opts.requested;
    if (opts.command == "batch") {
        parse_batch(flags, opts, benchmark_job_limit.value_or(SIZE_MAX));
        return opts;
    }
    if (operation == Operation::analyze && flags.count("--synthetic")) {
        opts.matrix = parse_matrix(flags);
        opts.input = "synthetic-" + opts.matrix->distribution;
    } else {
        opts.input = take(flags, "--input", true);
    }
    const bool generate = operation == Operation::generate;
    // Benchmark generation compares images in memory without writing a fixture.
    const bool save_fixture = generate && !benchmark_job_limit;
    if (opts.command != "info") opts.output = take(flags, "--output", save_fixture || opts.command == "copy");
    if (!operation) {
        if (!flags.empty()) throw std::invalid_argument("unsupported option " + flags.begin()->first);
        return opts;
    }

    if (save_fixture || operation == Operation::verify) opts.manifest = take(flags, "--manifest", true);
    if (generate) {
        opts.trial = domain::FixtureConfig::parse(take(flags, "--rate", true), take(flags, "--seed", true));
    }
    if (operation == Operation::verify) opts.cover = take(flags, "--cover", true);

    // In generate, --output is a PGM. Its report still goes to stdout.
    opts.execution_output = take(flags, "--execution-output");
    const auto format = take(flags, "--format");
    if (format == "json-inline") {
        // Keep the response on stdout. Reject options that would implicitly start a benchmark,
        // sample timings or create additional files.
        if (operation != Operation::analyze || benchmark_job_limit || !opts.output.empty() ||
            !opts.execution_output.empty() || flags.count("--warmup") || flags.count("--repetitions"))
            throw std::invalid_argument("json-inline requires a single analyze without files or timing options");
        opts.inline_analysis = true;
        opts.format = io::ReportFormat::json;
    } else {
        opts.format = parse_format(format, !generate && !opts.output.empty());
    }
    opts.performance = parse_timing(flags, opts);
    // The take calls consumed the input and presentation flags. The remaining options configure
    // CUDA launches or the distribution of CPU work.
    opts.execution = execution::parse_config(flags, *operation);
    if (opts.execution->tuning_for(execution::Kernel::histogram).trace_assignments &&
        !benchmark_job_limit && opts.execution_output.empty())
        throw std::invalid_argument("--trace-assignments on requires --execution-output");
    return opts;
}

} // namespace stegano::cli
