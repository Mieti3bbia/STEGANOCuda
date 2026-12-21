#pragma once

#include "stegano/execution/traversal.hpp"
#include "stegano/execution/cpu_schedule.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace stegano::execution {

enum class Kernel { histogram, rs, fixture, fidelity, merge };
enum class Operation { analyze, generate, verify };
enum class GridMode { automatic, manual, hybrid };
enum class Aggregation { none, global, warp, block, partial };
enum class Reduction { none, thread, shared, shuffle };
using Options = std::map<std::string, std::string>;

struct InvalidLaunch : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

const char* name(Kernel kernel);
const char* name(GridMode mode);
const char* name(Aggregation strategy);
const char* name(Reduction strategy);

struct Shape {
    std::uint32_t x{1}, y{1}, z{1};
};

struct BlockChoice {
    Shape dimensions;
    std::uint32_t warps{}; // Nonzero selects the full-warp shorthand.
};

struct GridChoice {
    GridMode mode{GridMode::automatic};
    Shape dimensions; // A zero marks an automatic axis in a mixed tuple only.
    std::uint32_t limit{};
};

// A missing choice inherits the common setting. An explicit "auto" grid
// overrides a manual default, so it must remain distinct from a missing grid.
struct KernelConfig {
    std::optional<bool> spatial;
    std::optional<BlockChoice> block;
    std::optional<GridChoice> grid;
};

struct Optimization {
    TileSchedule schedule{TileSchedule::legacy};
    unsigned tiles_per_claim{1};
    bool trace_assignments{};
    Aggregation aggregation{};
    Reduction reduction{};
    unsigned elements{1}, tile_width{}, tile_height{};
    unsigned replicas{1}, padding{}, subgroup{32};
    std::uint64_t requested_bytes{}; // Zero requests the exact requirement.

    // Used by option validation, the launch planner and the execution report.
    bool shared_histogram() const {
        return aggregation == Aggregation::block || aggregation == Aggregation::partial;
    }
    bool uses_subgroups() const {
        return aggregation == Aggregation::warp || reduction == Reduction::shuffle;
    }
    bool valid_subgroup() const {
        return subgroup >= 2 && subgroup <= 32 && (subgroup & (subgroup - 1)) == 0;
    }
};

struct MemoryConfig {
    unsigned streams{1}, chunk_rows{};
    bool pinned{}, asynchronous{}, reuse{}, overlap{};
};

// Request from the CLI. At this point we know neither the image dimensions
// nor how many blocks the selected kernel can keep resident on the GPU.
struct ExecutionConfig {
    std::string backend{"cpu"};
    int device{};
    KernelConfig defaults;
    std::array<KernelConfig, 5> overrides{};
    std::array<Optimization, 5> tuning{};
    MemoryConfig memory;
    CpuConfig cpu;

    // Keep the enum-to-array mapping here. Kernel-specific overrides may
    // still be empty until resolve() combines them with the common defaults.
    KernelConfig& overrides_for(Kernel k) { return overrides.at(static_cast<std::size_t>(k)); }
    const KernelConfig& overrides_for(Kernel k) const { return overrides.at(static_cast<std::size_t>(k)); }
    Optimization& tuning_for(Kernel k) { return tuning.at(static_cast<std::size_t>(k)); }
    const Optimization& tuning_for(Kernel k) const { return tuning.at(static_cast<std::size_t>(k)); }

    // M08B sets the same schedule for histogram and RS, even if RS is empty.
    bool uses_tile_schedule() const {
        return tuning_for(Kernel::histogram).schedule != TileSchedule::legacy;
    }
};

ExecutionConfig parse_config(const Options& options, Operation operation);
std::uint64_t unsigned_value(std::string_view text, std::string_view option, std::uint64_t max,
                             bool zero_allowed = false);
std::uint64_t checked_product(std::uint64_t a, std::uint64_t b, const char* field);
std::uint64_t checked_sum(std::uint64_t a, std::uint64_t b, const char* field);

struct DeviceLimits {
    Shape block, grid;
    unsigned threads_per_block{}, threads_per_sm{}, warp_size{};
    std::uint64_t shared_bytes{};
    unsigned copy_engines{};
    std::uint64_t optin_shared_bytes{};
};

struct KernelLimits {
    unsigned threads_per_block{}, registers_per_thread{};
    std::uint64_t static_shared_bytes{}, max_dynamic_bytes{};
};

// Effective plan for one kernel on one band height. For RS, columns counts
// complete groups of four pixels per row. For the histogram it counts pixels.
// The merge is a separate 1D operation with one work item per intensity bin.
struct Launch {
    Kernel kernel{};
    bool spatial{}, automatic_block{}, reduced_block{}, limited_grid{};
    GridMode mode{};
    KernelLimits limits{};
    std::uint64_t columns{}, rows{}, work_items{};
    Shape block{}, grid{}; // Threads per block and blocks per grid, respectively.
    std::uint64_t threads_per_block{}, blocks{}, threads{}, warps_per_block{}, warps{};
    unsigned max_warps_per_sm{}, active_blocks_per_sm{}, active_warps_per_sm{};
    double lane_fill{}, theoretical_occupancy{};
    Optimization tuning;
    std::uint64_t required_bytes{}, dynamic_bytes{}, partial_bytes{}, instances{1};
    // Both the grid calculation and the optimized kernel use this exact map.
    // A linear traversal flattens the domain here, retaining columns/rows above
    // for the report and for reconstructing the original image row.
    Mapping mapping{};
};

// Device queries stay in the CUDA target. Tests can supply explicit limits
// without linking the runtime or reporting a simulated hardware result.
using Residency = std::function<unsigned(unsigned)>;
using DynamicResidency = std::function<unsigned(unsigned, std::uint64_t)>;
Launch resolve(const ExecutionConfig& config, Kernel kernel, std::uint64_t width,
               std::uint64_t height, const DeviceLimits& device, KernelLimits limits,
               const DynamicResidency& resident_blocks);
Launch resolve(const ExecutionConfig& config, Kernel kernel, std::uint64_t width,
               std::uint64_t height, const DeviceLimits& device, KernelLimits limits,
               const Residency& resident_blocks);

// Contiguous full-row chunks. The first long_count bands have "rows" rows,
// all remaining bands have short_rows. Equal heights share a launch plan.
struct Bands {
    std::uint64_t count{}, rows{}, long_count{}, short_rows{};
    std::uint64_t height(std::uint64_t i) const { return i < long_count ? rows : short_rows; }
};
Bands partition(std::uint64_t height, const MemoryConfig& memory, unsigned copy_engines);

struct Timings {
    double allocation_ms{}, upload_ms{}, kernels_ms{}, download_ms{}, compute_path_ms{};
    std::optional<double> histogram_ms, rs_ms; // M08B has a single ordered kernel pair.
};

// Only the extra diagnostic pass populates this record. owners[tile] is
// a zero-based flattened block ID. Idle blocks remain in both arrays.
struct TileTrace {
    std::vector<unsigned> owners;
    std::vector<std::uint64_t> tiles, items, attempts;
    std::uint64_t idle{}, successful{}, exhausted{};
    std::optional<double> balance, imbalance, cv;
    std::vector<double> control_ms;
};

const char* name(TileSchedule policy);
TileTrace verify_tiles(const Launch& plan, std::vector<unsigned> owners,
                       std::vector<std::uint64_t> attempts, std::uint64_t tickets);

struct DeviceRun {
    int ordinal{}, visible_devices{}, major{}, minor{}, sm_count{}, driver{}, runtime{}, toolkit{};
    std::string model, uuid;
    DeviceLimits limits;
    std::uint64_t total_memory{}, free_memory{}, allocation_bytes{};
    std::vector<Launch> launches;
    std::vector<TileTrace> tile_traces;
    bool tile_reference_checked{};
    MemoryConfig memory;
    std::uint64_t chunks{}, reused_slots{}, staging_bytes{}, reserved_bytes{};
    Timings timings;
};

} // namespace stegano::execution
